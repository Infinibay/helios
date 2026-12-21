//! Local guest-side `HCMD` Vulkan command buffer recorder (Class A Pure Local, 0 wire traffic
//! until `vkQueueSubmit` / `vkQueueSubmit2`, Spec 03 §1.2 & §5.3).

use ash::vk::{self, Handle};
use helios_proto::cmd_stream::{
    cmd_op, CmdBeginQueryArgs, CmdBeginRenderPassHeader, CmdBeginRenderingHeader,
    CmdBindDescriptorSetsHeader, CmdBindIndexBufferArgs, CmdBindPipelineArgs, CmdBlitImageHeader,
    CmdBufferBarrier2Pod, CmdBufferCopyRegion, CmdBufferImageCopyRegion, CmdClearAttachmentPod,
    CmdClearAttachmentsHeader, CmdClearColorImageHeader, CmdClearDepthStencilImageHeader,
    CmdClearRectPod, CmdClearValuePod, CmdCopyBufferHeader, CmdCopyBufferImageHeader,
    CmdCopyImageHeader, CmdCopyQueryPoolResultsArgs, CmdDispatchArgs, CmdDispatchIndirectArgs,
    CmdDrawArgs, CmdDrawIndexedArgs, CmdDrawIndexedIndirectArgs, CmdDrawIndirectArgs,
    CmdDrawIndirectCountArgs, CmdEndQueryArgs, CmdFillBufferArgs, CmdImageBarrier2Pod,
    CmdImageBlitRegion, CmdImageCopyRegion, CmdImageResolveRegion, CmdImageSubresourceLayersPod,
    CmdImageSubresourceRangePod, CmdMemoryBarrier2Pod, CmdNextSubpassArgs,
    CmdPushConstantsHeader, CmdPushDescriptorSetHeader, CmdRect2DPod, CmdRenderingAttachmentPod,
    CmdResetQueryPoolArgs, CmdResolveImageHeader, CmdSetBlendConstantsArgs,
    CmdSetColorBlendEquationPod, CmdSetCullFrontTopologyArgs, CmdSetDepthBiasArgs,
    CmdSetDepthBoundsArgs, CmdSetDepthStencilEnableOpsArgs, CmdSetEds2StateArgs,
    CmdSetEvent2Header, CmdSetLineWidthArgs, CmdSetStencilRefMaskArgs, CmdSetU32Arg,
    CmdStreamWriter, CmdUpdateBufferHeader, CmdViewportPod, CmdWaitEvents2Header,
    CmdWriteTimestamp2Args, CmdResetEvent2Args, HCMD_FLAG_DYNAMIC_RENDERING, HCMD_FLAG_SECONDARY,
};
use helios_proto::handle::HeliosHandle;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmdBufLifecycle {
    Initial,
    Recording,
    Executable,
}

/// Converts a Vulkan `vk::ClearValue` union into a 16-byte POD [`CmdClearValuePod`].
#[inline]
pub fn clear_value_to_pod(v: &vk::ClearValue) -> CmdClearValuePod {
    // SAFETY: `vk::ClearValue` is a 16-byte C union of `[u32; 4]`-sized color/depth-stencil variants.
    let words = unsafe { v.color.uint32 };
    CmdClearValuePod { words }
}

/// Converts a Vulkan `vk::ClearColorValue` union into a 16-byte POD [`CmdClearValuePod`].
#[inline]
pub fn clear_color_to_pod(v: &vk::ClearColorValue) -> CmdClearValuePod {
    // SAFETY: `vk::ClearColorValue` is a 16-byte C union (`[u32; 4]` / `[f32; 4]` / `[i32; 4]`).
    let words = unsafe { v.uint32 };
    CmdClearValuePod { words }
}

#[inline]
pub fn subresource_layers_to_pod(s: &vk::ImageSubresourceLayers) -> CmdImageSubresourceLayersPod {
    CmdImageSubresourceLayersPod {
        aspect_mask: s.aspect_mask.as_raw(),
        mip_level: s.mip_level,
        base_array_layer: s.base_array_layer,
        layer_count: s.layer_count,
    }
}

#[inline]
pub fn subresource_range_to_pod(r: &vk::ImageSubresourceRange) -> CmdImageSubresourceRangePod {
    CmdImageSubresourceRangePod {
        aspect_mask: r.aspect_mask.as_raw(),
        base_mip_level: r.base_mip_level,
        level_count: r.level_count,
        base_array_layer: r.base_array_layer,
        layer_count: r.layer_count,
        _pad: 0,
    }
}

/// Guest-side command buffer state embedded inside `IcdCommandBuffer`.
pub struct CmdRecorder {
    pub level: vk::CommandBufferLevel,
    pub state: CmdBufLifecycle,
    pub writer: CmdStreamWriter,
    pub finalized_bytes: Vec<u8>,
    /// Exact `(buffer_handle, dst_offset, size)` byte ranges targeted by GPU-write transfer ops
    /// (`COPY_IMAGE_TO_BUFFER`, `COPY_BUFFER`, `FILL_BUFFER`, `UPDATE_BUFFER`,
    /// `COPY_QUERY_POOL_RESULTS`, transform feedback) so `HostShadow` readback only pulls exact
    /// GPU-written sub-ranges (`u64::MAX` = remainder of buffer) and never clobbers sibling
    /// slices inside 16 MiB DXVK ring buffers.
    pub gpu_write_ranges: Vec<(HeliosHandle, u64, u64)>,
    /// Set when any compute dispatch is recorded into this command buffer.
    pub has_compute_dispatch: bool,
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
            gpu_write_ranges: Vec::new(),
            has_compute_dispatch: false,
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
        self.gpu_write_ranges.clear();
        self.has_compute_dispatch = false;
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
        self.gpu_write_ranges.clear();
        self.has_compute_dispatch = false;
        self.state = CmdBufLifecycle::Initial;
    }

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

    // -----------------------------------------------------------------------
    // Transfers, Blits, Resolves & Clears
    // -----------------------------------------------------------------------

    pub fn cmd_copy_buffer(
        &mut self,
        src_buffer: vk::Buffer,
        dst_buffer: vk::Buffer,
        regions: &[CmdBufferCopyRegion],
    ) {
        let dst_h = HeliosHandle(dst_buffer.as_raw());
        for r in regions {
            if r.size > 0 {
                self.gpu_write_ranges.push((dst_h, r.dst_offset, r.size));
            }
        }
        let hdr = CmdCopyBufferHeader {
            src_buffer: HeliosHandle(src_buffer.as_raw()),
            dst_buffer: dst_h,
        };
        self.writer
            .push_record_with(cmd_op::COPY_BUFFER2, 0, |rb| {
                rb.write_pod(&hdr);
                rb.write_pod_slice(regions);
            });
    }

    pub fn cmd_copy_image2(
        &mut self,
        src_image: vk::Image,
        src_image_layout: vk::ImageLayout,
        dst_image: vk::Image,
        dst_image_layout: vk::ImageLayout,
        regions: &[CmdImageCopyRegion],
    ) {
        let hdr = CmdCopyImageHeader {
            src_image: HeliosHandle(src_image.as_raw()),
            dst_image: HeliosHandle(dst_image.as_raw()),
            src_image_layout: src_image_layout.as_raw(),
            dst_image_layout: dst_image_layout.as_raw(),
        };
        self.writer
            .push_record_with(cmd_op::COPY_IMAGE2, 0, |rb| {
                rb.write_pod(&hdr);
                rb.write_pod_slice(regions);
            });
    }

    pub fn cmd_copy_buffer_to_image2(
        &mut self,
        buffer: vk::Buffer,
        image: vk::Image,
        image_layout: vk::ImageLayout,
        regions: &[CmdBufferImageCopyRegion],
    ) {
        let hdr = CmdCopyBufferImageHeader {
            buffer: HeliosHandle(buffer.as_raw()),
            image: HeliosHandle(image.as_raw()),
            image_layout: image_layout.as_raw(),
            _pad: 0,
        };
        self.writer
            .push_record_with(cmd_op::COPY_BUFFER_TO_IMAGE2, 0, |rb| {
                rb.write_pod(&hdr);
                rb.write_pod_slice(regions);
            });
    }

    pub fn cmd_copy_image_to_buffer2(
        &mut self,
        image: vk::Image,
        image_layout: vk::ImageLayout,
        buffer: vk::Buffer,
        regions: &[CmdBufferImageCopyRegion],
    ) {
        let dst_h = HeliosHandle(buffer.as_raw());
        if let Some(min_off) = regions.iter().map(|r| r.buffer_offset).min() {
            self.gpu_write_ranges.push((dst_h, min_off, u64::MAX));
        }
        let hdr = CmdCopyBufferImageHeader {
            buffer: dst_h,
            image: HeliosHandle(image.as_raw()),
            image_layout: image_layout.as_raw(),
            _pad: 0,
        };
        self.writer
            .push_record_with(cmd_op::COPY_IMAGE_TO_BUFFER2, 0, |rb| {
                rb.write_pod(&hdr);
                rb.write_pod_slice(regions);
            });
    }

    pub fn cmd_blit_image2(
        &mut self,
        src_image: vk::Image,
        src_image_layout: vk::ImageLayout,
        dst_image: vk::Image,
        dst_image_layout: vk::ImageLayout,
        filter: vk::Filter,
        regions: &[CmdImageBlitRegion],
    ) {
        let hdr = CmdBlitImageHeader {
            src_image: HeliosHandle(src_image.as_raw()),
            dst_image: HeliosHandle(dst_image.as_raw()),
            src_image_layout: src_image_layout.as_raw(),
            dst_image_layout: dst_image_layout.as_raw(),
            filter: filter.as_raw(),
            _pad: 0,
        };
        self.writer
            .push_record_with(cmd_op::BLIT_IMAGE2, 0, |rb| {
                rb.write_pod(&hdr);
                rb.write_pod_slice(regions);
            });
    }

    pub fn cmd_resolve_image2(
        &mut self,
        src_image: vk::Image,
        src_image_layout: vk::ImageLayout,
        dst_image: vk::Image,
        dst_image_layout: vk::ImageLayout,
        regions: &[CmdImageResolveRegion],
    ) {
        let hdr = CmdResolveImageHeader {
            src_image: HeliosHandle(src_image.as_raw()),
            dst_image: HeliosHandle(dst_image.as_raw()),
            src_image_layout: src_image_layout.as_raw(),
            dst_image_layout: dst_image_layout.as_raw(),
        };
        self.writer
            .push_record_with(cmd_op::RESOLVE_IMAGE2, 0, |rb| {
                rb.write_pod(&hdr);
                rb.write_pod_slice(regions);
            });
    }

    pub fn cmd_fill_buffer(
        &mut self,
        dst_buffer: vk::Buffer,
        dst_offset: vk::DeviceSize,
        size: vk::DeviceSize,
        data: u32,
    ) {
        let dst_h = HeliosHandle(dst_buffer.as_raw());
        self.gpu_write_ranges.push((dst_h, dst_offset, size));
        let args = CmdFillBufferArgs {
            dst_buffer: dst_h,
            dst_offset,
            size,
            data,
            _pad: 0,
        };
        self.writer.push_pod(cmd_op::FILL_BUFFER, 0, &args);
    }

    pub fn cmd_update_buffer(
        &mut self,
        dst_buffer: vk::Buffer,
        dst_offset: vk::DeviceSize,
        data: &[u8],
    ) {
        let dst_h = HeliosHandle(dst_buffer.as_raw());
        self.gpu_write_ranges.push((dst_h, dst_offset, data.len() as u64));
        let hdr = CmdUpdateBufferHeader {
            dst_buffer: dst_h,
            dst_offset,
        };
        self.writer
            .push_record_with(cmd_op::UPDATE_BUFFER, 0, |rb| {
                rb.write_pod(&hdr);
                rb.write_bytes(data);
            });
    }

    pub fn cmd_clear_color_image(
        &mut self,
        image: vk::Image,
        image_layout: vk::ImageLayout,
        color: CmdClearValuePod,
        ranges: &[CmdImageSubresourceRangePod],
    ) {
        let hdr = CmdClearColorImageHeader {
            image: HeliosHandle(image.as_raw()),
            image_layout: image_layout.as_raw(),
            _pad: 0,
            color,
        };
        self.writer
            .push_record_with(cmd_op::CLEAR_COLOR_IMAGE, 0, |rb| {
                rb.write_pod(&hdr);
                rb.write_pod_slice(ranges);
            });
    }

    pub fn cmd_clear_depth_stencil_image(
        &mut self,
        image: vk::Image,
        image_layout: vk::ImageLayout,
        depth: f32,
        stencil: u32,
        ranges: &[CmdImageSubresourceRangePod],
    ) {
        let hdr = CmdClearDepthStencilImageHeader {
            image: HeliosHandle(image.as_raw()),
            image_layout: image_layout.as_raw(),
            depth,
            stencil,
            _pad: 0,
        };
        self.writer
            .push_record_with(cmd_op::CLEAR_DEPTH_STENCIL_IMAGE, 0, |rb| {
                rb.write_pod(&hdr);
                rb.write_pod_slice(ranges);
            });
    }

    pub fn cmd_clear_attachments(
        &mut self,
        attachments: &[CmdClearAttachmentPod],
        rects: &[CmdClearRectPod],
    ) {
        let hdr = CmdClearAttachmentsHeader {
            attachment_count: attachments.len() as u32,
            rect_count: rects.len() as u32,
        };
        self.writer
            .push_record_with(cmd_op::CLEAR_ATTACHMENTS, 0, |rb| {
                rb.write_pod(&hdr);
                rb.write_pod_slice(attachments);
                rb.write_pod_slice(rects);
            });
    }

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
        self.writer
            .push_record_with(cmd_op::WAIT_EVENTS2, 0, |rb| {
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
    ) {
        self.writer.mark_flag(HCMD_FLAG_DYNAMIC_RENDERING);
        let hdr = CmdBeginRenderingHeader {
            flags,
            layer_count,
            view_mask,
            has_depth: u8::from(depth_attachment.is_some()),
            has_stencil: u8::from(stencil_attachment.is_some()),
            _pad: [0; 2],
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
        self.writer.push_raw_record(cmd_op::END_RENDER_PASS2, 0, &[]);
    }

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

    pub fn cmd_end_query_indexed(
        &mut self,
        query_pool: vk::QueryPool,
        query: u32,
        index: u32,
    ) {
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
        let pipe = vk::Pipeline::from_raw(HeliosHandle::pack(HandleType::Pipeline, 1, 1, 7).raw());
        pri.cmd_bind_pipeline(vk::PipelineBindPoint::COMPUTE, pipe);
        pri.cmd_dispatch(4, 2, 1);
        assert_eq!(
            pri.cmd_execute_secondary(&sec.finalized_bytes),
            vk::Result::SUCCESS
        );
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
        assert_eq!(
            (disp.group_count_x, disp.group_count_y, disp.group_count_z),
            (4, 2, 1)
        );

        let (h3, mut r3) = reader.next_record().unwrap().unwrap();
        assert_eq!(h3.opcode, cmd_op::DRAW);
        let draw: CmdDrawArgs = *r3.read_pod().unwrap();
        assert_eq!(draw.vertex_count, 3);
        assert!(reader.next_record().unwrap().is_none());
    }

    #[test]
    fn record_dynamic_rendering_renderpass_and_transfers() {
        let mut rec = CmdRecorder::new(vk::CommandBufferLevel::PRIMARY);
        rec.begin();
        let view = HeliosHandle::pack(HandleType::ImageView, 1, 1, 0);
        let color_att = CmdRenderingAttachmentPod {
            image_view: view,
            image_layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL.as_raw(),
            load_op: vk::AttachmentLoadOp::CLEAR.as_raw(),
            store_op: vk::AttachmentStoreOp::STORE.as_raw(),
            clear_value: CmdClearValuePod::color_f32(0.1, 0.2, 0.3, 1.0),
            ..Default::default()
        };
        rec.cmd_begin_rendering(
            0,
            vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: 1280,
                    height: 720,
                },
            },
            1,
            0,
            &[color_att],
            None,
            None,
        );
        rec.cmd_set_cull_front_topology(0, vk::CullModeFlags::BACK.as_raw());
        rec.cmd_end_rendering();

        let rp = vk::RenderPass::from_raw(HeliosHandle::pack(HandleType::RenderPass, 1, 1, 2).raw());
        let fb =
            vk::Framebuffer::from_raw(HeliosHandle::pack(HandleType::Framebuffer, 1, 1, 3).raw());
        rec.cmd_begin_render_pass2(
            rp,
            fb,
            vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: 800,
                    height: 600,
                },
            },
            vk::SubpassContents::INLINE,
            &[CmdClearValuePod::color_f32(0.0, 0.0, 0.0, 1.0)],
        );
        rec.cmd_end_render_pass2();
        assert_eq!(rec.end(), vk::Result::SUCCESS);

        let mut aligned = AlignedBuf::new();
        aligned.copy_from_slice(&rec.finalized_bytes);
        let mut reader = CmdStreamReader::new(aligned.as_bytes()).unwrap();
        assert_eq!(reader.header().cmd_count, 5);

        let (h1, mut r1) = reader.next_record().unwrap().unwrap();
        assert_eq!(h1.opcode, cmd_op::BEGIN_RENDERING);
        let br: CmdBeginRenderingHeader = *r1.read_pod().unwrap();
        assert_eq!((br.render_area.width, br.render_area.height), (1280, 720));
        let colors: &[CmdRenderingAttachmentPod] = r1.read_pod_slice(16).unwrap();
        assert_eq!(colors.len(), 1);
        assert_eq!(colors[0].image_view, view);

        let (h2, _) = reader.next_record().unwrap().unwrap();
        assert_eq!(h2.opcode, cmd_op::SET_CULL_FRONT_TOPOLOGY);
        let (h3, _) = reader.next_record().unwrap().unwrap();
        assert_eq!(h3.opcode, cmd_op::END_RENDERING);
        let (h4, mut r4) = reader.next_record().unwrap().unwrap();
        assert_eq!(h4.opcode, cmd_op::BEGIN_RENDER_PASS2);
        let rp_hdr: CmdBeginRenderPassHeader = *r4.read_pod().unwrap();
        assert_eq!(rp_hdr.render_pass.raw(), rp.as_raw());
        let clears: &[CmdClearValuePod] = r4.read_pod_slice(16).unwrap();
        assert_eq!(clears.len(), 1);
        let (h5, _) = reader.next_record().unwrap().unwrap();
        assert_eq!(h5.opcode, cmd_op::END_RENDER_PASS2);
        assert!(reader.next_record().unwrap().is_none());
    }

    #[test]
    fn record_barrier_dependency_flags_and_new_dynamic_states() {
        let mut rec = CmdRecorder::new(vk::CommandBufferLevel::PRIMARY);
        rec.begin();
        let dep_flags = vk::DependencyFlags::BY_REGION.as_raw() as u16;
        let mem = CmdMemoryBarrier2Pod {
            src_stage_mask: vk::PipelineStageFlags2::ALL_COMMANDS.as_raw(),
            src_access_mask: 0,
            dst_stage_mask: vk::PipelineStageFlags2::ALL_COMMANDS.as_raw(),
            dst_access_mask: 0,
        };
        rec.cmd_pipeline_barrier2(dep_flags, &[mem], &[], &[]);
        rec.cmd_set_depth_clip_negative_one_to_one(true);
        rec.cmd_set_line_stipple(3, 0xA5A5);
        rec.cmd_set_line_stipple_enable(true);
        rec.cmd_set_tessellation_domain_origin(
            vk::TessellationDomainOrigin::LOWER_LEFT.as_raw(),
        );
        rec.cmd_set_rasterization_stream(2);
        assert_eq!(rec.end(), vk::Result::SUCCESS);

        let mut aligned = AlignedBuf::new();
        aligned.copy_from_slice(&rec.finalized_bytes);
        let mut reader = CmdStreamReader::new(aligned.as_bytes()).unwrap();
        assert_eq!(reader.header().cmd_count, 6);

        let (hb, mut rb) = reader.next_record().unwrap().unwrap();
        assert_eq!(hb.opcode, cmd_op::PIPELINE_BARRIER2);
        assert_eq!(hb.flags, dep_flags);
        let mems: &[CmdMemoryBarrier2Pod] = rb.read_pod_slice(16).unwrap();
        assert_eq!(mems.len(), 1);
        assert_eq!(mems[0].src_stage_mask, mem.src_stage_mask);

        let (h1, mut r1) = reader.next_record().unwrap().unwrap();
        assert_eq!(h1.opcode, cmd_op::SET_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE);
        assert_eq!(r1.read_pod::<CmdSetU32Arg>().unwrap().value, 1);

        let (h2, mut r2) = reader.next_record().unwrap().unwrap();
        assert_eq!(h2.opcode, cmd_op::SET_LINE_STIPPLE);
        let stipple: &[u32; 2] = r2.read_pod().unwrap();
        assert_eq!(*stipple, [3, 0xA5A5]);

        let (h3, mut r3) = reader.next_record().unwrap().unwrap();
        assert_eq!(h3.opcode, cmd_op::SET_LINE_STIPPLE_ENABLE);
        assert_eq!(r3.read_pod::<CmdSetU32Arg>().unwrap().value, 1);

        let (h4, mut r4) = reader.next_record().unwrap().unwrap();
        assert_eq!(h4.opcode, cmd_op::SET_TESSELLATION_DOMAIN_ORIGIN);
        assert_eq!(
            r4.read_pod::<CmdSetU32Arg>().unwrap().value,
            vk::TessellationDomainOrigin::LOWER_LEFT.as_raw() as u32
        );

        let (h5, mut r5) = reader.next_record().unwrap().unwrap();
        assert_eq!(h5.opcode, cmd_op::SET_RASTERIZATION_STREAM);
        assert_eq!(r5.read_pod::<CmdSetU32Arg>().unwrap().value, 2);

        assert!(reader.next_record().unwrap().is_none());
    }
}

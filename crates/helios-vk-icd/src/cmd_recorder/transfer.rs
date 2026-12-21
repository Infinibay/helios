//! Buffer/image transfer, blit, resolve, and clear command recording.

use super::*;

impl CmdRecorder {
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
        self.writer.push_record_with(cmd_op::COPY_BUFFER2, 0, |rb| {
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
        self.writer.push_record_with(cmd_op::COPY_IMAGE2, 0, |rb| {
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
        self.writer.push_record_with(cmd_op::BLIT_IMAGE2, 0, |rb| {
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
        self.gpu_write_ranges
            .push((dst_h, dst_offset, data.len() as u64));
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
}

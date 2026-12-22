//! HCMD buffer/image copy, blit, resolve, fill, update, and clear replay (`0x0030..=0x0039`).

use super::*;
use helios_proto::cmd_stream::{CmdRecordHeader, CmdRecordReader};

impl VmVkDevice {
    pub(super) fn replay_transfer(
        &mut self,
        cmd_buf: vk::CommandBuffer,
        rec_hdr: CmdRecordHeader,
        mut rec: CmdRecordReader<'_>,
    ) -> Result<(), String> {
        match rec_hdr.opcode {
            // -----------------------------------------------------------
            // 0x0030..=0x0039: Transfer & Image/Buffer Clears
            // -----------------------------------------------------------
            cmd_op::COPY_BUFFER2 => {
                let h: &CmdCopyBufferHeader = rec.read_pod().map_err(|e| e.to_string())?;
                let regions: &[CmdBufferCopyRegion] =
                    rec.read_pod_slice(16_384).map_err(|e| e.to_string())?;
                if let (Some(src), Some(dst)) = (
                    self.buffers
                        .get(h.src_buffer)
                        .ok()
                        .and_then(|b| b.vk_buffer),
                    self.buffers
                        .get(h.dst_buffer)
                        .ok()
                        .and_then(|b| b.vk_buffer),
                ) {
                    self.scratch.buf_copies.clear();
                    self.scratch.buf_copies.reserve(regions.len());
                    for reg in regions {
                        self.scratch.buf_copies.push(vk::BufferCopy {
                            src_offset: reg.src_offset,
                            dst_offset: reg.dst_offset,
                            size: reg.size,
                        });
                    }
                    if !self.scratch.buf_copies.is_empty() {
                        // SAFETY: `src` and `dst` belong to `self.device`.
                        unsafe {
                            self.device.cmd_copy_buffer(
                                cmd_buf,
                                src,
                                dst,
                                &self.scratch.buf_copies,
                            );
                        }
                    }
                }
            }
            cmd_op::COPY_IMAGE2 => {
                let h: &CmdCopyImageHeader = rec.read_pod().map_err(|e| e.to_string())?;
                let regs_pod: &[CmdImageCopyRegion] =
                    rec.read_pod_slice(16_384).map_err(|e| e.to_string())?;
                if let (Ok(src), Ok(dst)) =
                    (self.images.get(h.src_image), self.images.get(h.dst_image))
                {
                    let src_img = src.vk_image;
                    let dst_img = dst.vk_image;
                    self.scratch.img_copies.clear();
                    self.scratch.img_copies.reserve(regs_pod.len());
                    for r in regs_pod {
                        self.scratch.img_copies.push(vk::ImageCopy {
                            src_subresource: to_vk_subresource_layers(r.src_subresource),
                            src_offset: vk::Offset3D {
                                x: r.src_offset[0],
                                y: r.src_offset[1],
                                z: r.src_offset[2],
                            },
                            dst_subresource: to_vk_subresource_layers(r.dst_subresource),
                            dst_offset: vk::Offset3D {
                                x: r.dst_offset[0],
                                y: r.dst_offset[1],
                                z: r.dst_offset[2],
                            },
                            extent: vk::Extent3D {
                                width: r.extent[0],
                                height: r.extent[1],
                                depth: r.extent[2],
                            },
                        });
                    }
                    if !self.scratch.img_copies.is_empty() {
                        // SAFETY: `src_img` and `dst_img` belong to `self.device`.
                        unsafe {
                            self.device.cmd_copy_image(
                                cmd_buf,
                                src_img,
                                vk::ImageLayout::from_raw(h.src_image_layout),
                                dst_img,
                                vk::ImageLayout::from_raw(h.dst_image_layout),
                                &self.scratch.img_copies,
                            );
                        }
                    }
                }
            }
            cmd_op::COPY_BUFFER_TO_IMAGE2 => {
                let h: &CmdCopyBufferImageHeader = rec.read_pod().map_err(|e| e.to_string())?;
                let regs_pod: &[CmdBufferImageCopyRegion] =
                    rec.read_pod_slice(16_384).map_err(|e| e.to_string())?;
                if let (Some(buf), Ok(img)) = (
                    self.buffers.get(h.buffer).ok().and_then(|b| b.vk_buffer),
                    self.images.get(h.image),
                ) {
                    let vk_img = img.vk_image;
                    self.scratch.buf_img_copies.clear();
                    self.scratch.buf_img_copies.reserve(regs_pod.len());
                    for r in regs_pod {
                        self.scratch.buf_img_copies.push(vk::BufferImageCopy {
                            buffer_offset: r.buffer_offset,
                            buffer_row_length: r.buffer_row_length,
                            buffer_image_height: r.buffer_image_height,
                            image_subresource: to_vk_subresource_layers(r.image_subresource),
                            image_offset: vk::Offset3D {
                                x: r.image_offset[0],
                                y: r.image_offset[1],
                                z: r.image_offset[2],
                            },
                            image_extent: vk::Extent3D {
                                width: r.image_extent[0],
                                height: r.image_extent[1],
                                depth: r.image_extent[2],
                            },
                        });
                    }
                    if !self.scratch.buf_img_copies.is_empty() {
                        // SAFETY: `buf` and `vk_img` belong to `self.device`.
                        unsafe {
                            self.device.cmd_copy_buffer_to_image(
                                cmd_buf,
                                buf,
                                vk_img,
                                vk::ImageLayout::from_raw(h.image_layout),
                                &self.scratch.buf_img_copies,
                            );
                        }
                    }
                }
            }
            cmd_op::COPY_IMAGE_TO_BUFFER2 => {
                let h: &CmdCopyBufferImageHeader = rec.read_pod().map_err(|e| e.to_string())?;
                let regs_pod: &[CmdBufferImageCopyRegion] =
                    rec.read_pod_slice(16_384).map_err(|e| e.to_string())?;
                if let (Some(buf), Ok(img)) = (
                    self.buffers.get(h.buffer).ok().and_then(|b| b.vk_buffer),
                    self.images.get(h.image),
                ) {
                    let vk_img = img.vk_image;
                    self.scratch.buf_img_copies.clear();
                    self.scratch.buf_img_copies.reserve(regs_pod.len());
                    for r in regs_pod {
                        self.scratch.buf_img_copies.push(vk::BufferImageCopy {
                            buffer_offset: r.buffer_offset,
                            buffer_row_length: r.buffer_row_length,
                            buffer_image_height: r.buffer_image_height,
                            image_subresource: to_vk_subresource_layers(r.image_subresource),
                            image_offset: vk::Offset3D {
                                x: r.image_offset[0],
                                y: r.image_offset[1],
                                z: r.image_offset[2],
                            },
                            image_extent: vk::Extent3D {
                                width: r.image_extent[0],
                                height: r.image_extent[1],
                                depth: r.image_extent[2],
                            },
                        });
                    }
                    if !self.scratch.buf_img_copies.is_empty() {
                        // SAFETY: `buf` and `vk_img` belong to `self.device`.
                        unsafe {
                            self.device.cmd_copy_image_to_buffer(
                                cmd_buf,
                                vk_img,
                                vk::ImageLayout::from_raw(h.image_layout),
                                buf,
                                &self.scratch.buf_img_copies,
                            );
                        }
                    }
                }
            }
            cmd_op::BLIT_IMAGE2 => {
                let h: &CmdBlitImageHeader = rec.read_pod().map_err(|e| e.to_string())?;
                let regs_pod: &[CmdImageBlitRegion] =
                    rec.read_pod_slice(16_384).map_err(|e| e.to_string())?;
                if let (Ok(src), Ok(dst)) =
                    (self.images.get(h.src_image), self.images.get(h.dst_image))
                {
                    let src_img = src.vk_image;
                    let dst_img = dst.vk_image;
                    self.scratch.img_blits.clear();
                    self.scratch.img_blits.reserve(regs_pod.len());
                    for r in regs_pod {
                        self.scratch.img_blits.push(vk::ImageBlit {
                            src_subresource: to_vk_subresource_layers(r.src_subresource),
                            src_offsets: [
                                vk::Offset3D {
                                    x: r.src_offsets[0][0],
                                    y: r.src_offsets[0][1],
                                    z: r.src_offsets[0][2],
                                },
                                vk::Offset3D {
                                    x: r.src_offsets[1][0],
                                    y: r.src_offsets[1][1],
                                    z: r.src_offsets[1][2],
                                },
                            ],
                            dst_subresource: to_vk_subresource_layers(r.dst_subresource),
                            dst_offsets: [
                                vk::Offset3D {
                                    x: r.dst_offsets[0][0],
                                    y: r.dst_offsets[0][1],
                                    z: r.dst_offsets[0][2],
                                },
                                vk::Offset3D {
                                    x: r.dst_offsets[1][0],
                                    y: r.dst_offsets[1][1],
                                    z: r.dst_offsets[1][2],
                                },
                            ],
                        });
                    }
                    if !self.scratch.img_blits.is_empty() {
                        // SAFETY: `src_img` and `dst_img` belong to `self.device`.
                        unsafe {
                            self.device.cmd_blit_image(
                                cmd_buf,
                                src_img,
                                vk::ImageLayout::from_raw(h.src_image_layout),
                                dst_img,
                                vk::ImageLayout::from_raw(h.dst_image_layout),
                                &self.scratch.img_blits,
                                vk::Filter::from_raw(h.filter),
                            );
                        }
                    }
                }
            }
            cmd_op::RESOLVE_IMAGE2 => {
                let h: &CmdResolveImageHeader = rec.read_pod().map_err(|e| e.to_string())?;
                let regs_pod: &[CmdImageResolveRegion] =
                    rec.read_pod_slice(16_384).map_err(|e| e.to_string())?;
                if let (Ok(src), Ok(dst)) =
                    (self.images.get(h.src_image), self.images.get(h.dst_image))
                {
                    let src_img = src.vk_image;
                    let dst_img = dst.vk_image;
                    self.scratch.img_resolves.clear();
                    self.scratch.img_resolves.reserve(regs_pod.len());
                    for r in regs_pod {
                        self.scratch.img_resolves.push(vk::ImageResolve {
                            src_subresource: to_vk_subresource_layers(r.src_subresource),
                            src_offset: vk::Offset3D {
                                x: r.src_offset[0],
                                y: r.src_offset[1],
                                z: r.src_offset[2],
                            },
                            dst_subresource: to_vk_subresource_layers(r.dst_subresource),
                            dst_offset: vk::Offset3D {
                                x: r.dst_offset[0],
                                y: r.dst_offset[1],
                                z: r.dst_offset[2],
                            },
                            extent: vk::Extent3D {
                                width: r.extent[0],
                                height: r.extent[1],
                                depth: r.extent[2],
                            },
                        });
                    }
                    if !self.scratch.img_resolves.is_empty() {
                        // SAFETY: `src_img` and `dst_img` belong to `self.device`.
                        unsafe {
                            self.device.cmd_resolve_image(
                                cmd_buf,
                                src_img,
                                vk::ImageLayout::from_raw(h.src_image_layout),
                                dst_img,
                                vk::ImageLayout::from_raw(h.dst_image_layout),
                                &self.scratch.img_resolves,
                            );
                        }
                    }
                }
            }
            cmd_op::FILL_BUFFER => {
                let a: &CmdFillBufferArgs = rec.read_pod().map_err(|e| e.to_string())?;
                if let Some(dst) = self
                    .buffers
                    .get(a.dst_buffer)
                    .ok()
                    .and_then(|b| b.vk_buffer)
                {
                    // SAFETY: `dst` belongs to `self.device`.
                    unsafe {
                        self.device
                            .cmd_fill_buffer(cmd_buf, dst, a.dst_offset, a.size, a.data);
                    }
                }
            }
            cmd_op::UPDATE_BUFFER => {
                let h: &CmdUpdateBufferHeader = rec.read_pod().map_err(|e| e.to_string())?;
                let data = rec.read_bytes(65_536).map_err(|e| e.to_string())?;
                if let Some(dst) = self
                    .buffers
                    .get(h.dst_buffer)
                    .ok()
                    .and_then(|b| b.vk_buffer)
                {
                    if !data.is_empty()
                        && data.len().is_multiple_of(4)
                        && h.dst_offset.is_multiple_of(4)
                    {
                        // SAFETY: `dst` belongs to `self.device` and `dst_offset` & `data.len()` are 4-byte aligned.
                        unsafe {
                            self.device
                                .cmd_update_buffer(cmd_buf, dst, h.dst_offset, data);
                        }
                    }
                }
            }
            cmd_op::CLEAR_COLOR_IMAGE => {
                let h: &CmdClearColorImageHeader = rec.read_pod().map_err(|e| e.to_string())?;
                let ranges_pod: &[CmdImageSubresourceRangePod] =
                    rec.read_pod_slice(4096).map_err(|e| e.to_string())?;
                if let Ok(img) = self.images.get(h.image) {
                    let vk_img = img.vk_image;
                    self.scratch.subresource_ranges.clear();
                    self.scratch.subresource_ranges.reserve(ranges_pod.len());
                    for &r in ranges_pod {
                        self.scratch
                            .subresource_ranges
                            .push(to_vk_subresource_range(r));
                    }
                    if !self.scratch.subresource_ranges.is_empty() {
                        let color = vk::ClearColorValue {
                            uint32: h.color.words,
                        };
                        // SAFETY: `vk_img` belongs to `self.device`.
                        unsafe {
                            self.device.cmd_clear_color_image(
                                cmd_buf,
                                vk_img,
                                vk::ImageLayout::from_raw(h.image_layout),
                                &color,
                                &self.scratch.subresource_ranges,
                            );
                        }
                    }
                }
            }
            cmd_op::CLEAR_DEPTH_STENCIL_IMAGE => {
                let h: &CmdClearDepthStencilImageHeader =
                    rec.read_pod().map_err(|e| e.to_string())?;
                let ranges_pod: &[CmdImageSubresourceRangePod] =
                    rec.read_pod_slice(4096).map_err(|e| e.to_string())?;
                if let Ok(img) = self.images.get(h.image) {
                    let vk_img = img.vk_image;
                    self.scratch.subresource_ranges.clear();
                    self.scratch.subresource_ranges.reserve(ranges_pod.len());
                    for &r in ranges_pod {
                        self.scratch
                            .subresource_ranges
                            .push(to_vk_subresource_range(r));
                    }
                    if !self.scratch.subresource_ranges.is_empty() {
                        let ds = vk::ClearDepthStencilValue {
                            depth: h.depth,
                            stencil: h.stencil,
                        };
                        // SAFETY: `vk_img` belongs to `self.device`.
                        unsafe {
                            self.device.cmd_clear_depth_stencil_image(
                                cmd_buf,
                                vk_img,
                                vk::ImageLayout::from_raw(h.image_layout),
                                &ds,
                                &self.scratch.subresource_ranges,
                            );
                        }
                    }
                }
            }

            _ => {
                // Forward-compatible ignore of unimplemented optional records.
            }
        }
        Ok(())
    }
}

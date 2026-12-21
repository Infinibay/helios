//! Vulkan 1.3 command buffer recording entrypoints (Class A pure local `HCMD`).

use super::*;

// ---------------------------------------------------------------------------
// Command Buffer Recording Entrypoints (Class A Pure Local HCMD)
// ---------------------------------------------------------------------------

pub(crate) unsafe extern "system" fn vk_cmd_begin_render_pass(
    cb: vk::CommandBuffer,
    p_begin: *const vk::RenderPassBeginInfo<'_>,
    contents: vk::SubpassContents,
) {
    ffi_guard((), || {
        if p_begin.is_null() {
            return;
        }
        // SAFETY: `cb` and `p_begin` validated non-null.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let bi = unsafe { &*p_begin };
            let clears: Vec<CmdClearValuePod> = if bi.clear_value_count > 0
                && !bi.p_clear_values.is_null()
            {
                unsafe { slice::from_raw_parts(bi.p_clear_values, bi.clear_value_count as usize) }
                    .iter()
                    .map(clear_value_to_pod)
                    .collect()
            } else {
                Vec::new()
            };
            cmd.recorder.lock().cmd_begin_render_pass2(
                bi.render_pass,
                bi.framebuffer,
                bi.render_area,
                contents,
                &clears,
            );
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_begin_render_pass2(
    cb: vk::CommandBuffer,
    p_begin: *const vk::RenderPassBeginInfo<'_>,
    p_subpass_begin: *const vk::SubpassBeginInfo<'_>,
) {
    ffi_guard((), || {
        if p_begin.is_null() {
            return;
        }
        let contents = if p_subpass_begin.is_null() {
            vk::SubpassContents::INLINE
        } else {
            // SAFETY: `p_subpass_begin` checked non-null above.
            unsafe { (*p_subpass_begin).contents }
        };
        // SAFETY: Validated non-null `p_begin`.
        unsafe { vk_cmd_begin_render_pass(cb, p_begin, contents) };
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_next_subpass(
    cb: vk::CommandBuffer,
    contents: vk::SubpassContents,
) {
    ffi_guard((), || {
        // SAFETY: `cb` is a valid `IcdCommandBuffer`.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_next_subpass2(contents);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_next_subpass2(
    cb: vk::CommandBuffer,
    p_subpass_begin: *const vk::SubpassBeginInfo<'_>,
    _p_subpass_end: *const vk::SubpassEndInfo<'_>,
) {
    ffi_guard((), || {
        let contents = if p_subpass_begin.is_null() {
            vk::SubpassContents::INLINE
        } else {
            // SAFETY: `p_subpass_begin` checked non-null above.
            unsafe { (*p_subpass_begin).contents }
        };
        // SAFETY: `cb` is a valid `IcdCommandBuffer`.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_next_subpass2(contents);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_end_render_pass(cb: vk::CommandBuffer) {
    ffi_guard((), || {
        // SAFETY: `cb` is a valid `IcdCommandBuffer`.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_end_render_pass2();
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_end_render_pass2(
    cb: vk::CommandBuffer,
    _p_subpass_end: *const vk::SubpassEndInfo<'_>,
) {
    ffi_guard((), || {
        // SAFETY: `cb` is a valid `IcdCommandBuffer`.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_end_render_pass2();
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_copy_buffer2(
    cb: vk::CommandBuffer,
    p_info: *const vk::CopyBufferInfo2<'_>,
) {
    ffi_guard((), || {
        if p_info.is_null() {
            return;
        }
        // SAFETY: `cb` and `p_info` validated non-null.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let info = unsafe { &*p_info };
            if info.region_count == 0 || info.p_regions.is_null() {
                return;
            }
            let regs: Vec<CmdBufferCopyRegion> =
                unsafe { slice::from_raw_parts(info.p_regions, info.region_count as usize) }
                    .iter()
                    .map(|r| CmdBufferCopyRegion {
                        src_offset: r.src_offset,
                        dst_offset: r.dst_offset,
                        size: r.size,
                    })
                    .collect();
            cmd.recorder
                .lock()
                .cmd_copy_buffer(info.src_buffer, info.dst_buffer, &regs);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_copy_image(
    cb: vk::CommandBuffer,
    src_image: vk::Image,
    src_image_layout: vk::ImageLayout,
    dst_image: vk::Image,
    dst_image_layout: vk::ImageLayout,
    region_count: u32,
    p_regions: *const vk::ImageCopy,
) {
    ffi_guard((), || {
        if region_count == 0 || p_regions.is_null() {
            return;
        }
        // SAFETY: `cb` and `p_regions` validated non-null.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let regs: Vec<CmdImageCopyRegion> =
                unsafe { slice::from_raw_parts(p_regions, region_count as usize) }
                    .iter()
                    .map(|r| CmdImageCopyRegion {
                        src_subresource: subresource_layers_to_pod(&r.src_subresource),
                        src_offset: [r.src_offset.x, r.src_offset.y, r.src_offset.z],
                        _pad0: 0,
                        dst_subresource: subresource_layers_to_pod(&r.dst_subresource),
                        dst_offset: [r.dst_offset.x, r.dst_offset.y, r.dst_offset.z],
                        _pad1: 0,
                        extent: [r.extent.width, r.extent.height, r.extent.depth],
                        _pad2: 0,
                    })
                    .collect();
            cmd.recorder.lock().cmd_copy_image2(
                src_image,
                src_image_layout,
                dst_image,
                dst_image_layout,
                &regs,
            );
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_copy_image2(
    cb: vk::CommandBuffer,
    p_info: *const vk::CopyImageInfo2<'_>,
) {
    ffi_guard((), || {
        if p_info.is_null() {
            return;
        }
        // SAFETY: `cb` and `p_info` validated non-null.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let info = unsafe { &*p_info };
            if info.region_count == 0 || info.p_regions.is_null() {
                return;
            }
            let regs: Vec<CmdImageCopyRegion> =
                unsafe { slice::from_raw_parts(info.p_regions, info.region_count as usize) }
                    .iter()
                    .map(|r| CmdImageCopyRegion {
                        src_subresource: subresource_layers_to_pod(&r.src_subresource),
                        src_offset: [r.src_offset.x, r.src_offset.y, r.src_offset.z],
                        _pad0: 0,
                        dst_subresource: subresource_layers_to_pod(&r.dst_subresource),
                        dst_offset: [r.dst_offset.x, r.dst_offset.y, r.dst_offset.z],
                        _pad1: 0,
                        extent: [r.extent.width, r.extent.height, r.extent.depth],
                        _pad2: 0,
                    })
                    .collect();
            cmd.recorder.lock().cmd_copy_image2(
                info.src_image,
                info.src_image_layout,
                info.dst_image,
                info.dst_image_layout,
                &regs,
            );
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_copy_buffer_to_image(
    cb: vk::CommandBuffer,
    src_buffer: vk::Buffer,
    dst_image: vk::Image,
    dst_image_layout: vk::ImageLayout,
    region_count: u32,
    p_regions: *const vk::BufferImageCopy,
) {
    ffi_guard((), || {
        if region_count == 0 || p_regions.is_null() {
            return;
        }
        // SAFETY: `cb` and `p_regions` validated non-null.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let regs: Vec<CmdBufferImageCopyRegion> =
                unsafe { slice::from_raw_parts(p_regions, region_count as usize) }
                    .iter()
                    .map(|r| CmdBufferImageCopyRegion {
                        buffer_offset: r.buffer_offset,
                        buffer_row_length: r.buffer_row_length,
                        buffer_image_height: r.buffer_image_height,
                        image_subresource: subresource_layers_to_pod(&r.image_subresource),
                        image_offset: [r.image_offset.x, r.image_offset.y, r.image_offset.z],
                        _pad0: 0,
                        image_extent: [
                            r.image_extent.width,
                            r.image_extent.height,
                            r.image_extent.depth,
                        ],
                        _pad1: 0,
                    })
                    .collect();
            cmd.recorder.lock().cmd_copy_buffer_to_image2(
                src_buffer,
                dst_image,
                dst_image_layout,
                &regs,
            );
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_copy_buffer_to_image2(
    cb: vk::CommandBuffer,
    p_info: *const vk::CopyBufferToImageInfo2<'_>,
) {
    ffi_guard((), || {
        if p_info.is_null() {
            return;
        }
        // SAFETY: `cb` and `p_info` validated non-null.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let info = unsafe { &*p_info };
            if info.region_count == 0 || info.p_regions.is_null() {
                return;
            }
            let regs: Vec<CmdBufferImageCopyRegion> =
                unsafe { slice::from_raw_parts(info.p_regions, info.region_count as usize) }
                    .iter()
                    .map(|r| CmdBufferImageCopyRegion {
                        buffer_offset: r.buffer_offset,
                        buffer_row_length: r.buffer_row_length,
                        buffer_image_height: r.buffer_image_height,
                        image_subresource: subresource_layers_to_pod(&r.image_subresource),
                        image_offset: [r.image_offset.x, r.image_offset.y, r.image_offset.z],
                        _pad0: 0,
                        image_extent: [
                            r.image_extent.width,
                            r.image_extent.height,
                            r.image_extent.depth,
                        ],
                        _pad1: 0,
                    })
                    .collect();
            cmd.recorder.lock().cmd_copy_buffer_to_image2(
                info.src_buffer,
                info.dst_image,
                info.dst_image_layout,
                &regs,
            );
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_copy_image_to_buffer(
    cb: vk::CommandBuffer,
    src_image: vk::Image,
    src_image_layout: vk::ImageLayout,
    dst_buffer: vk::Buffer,
    region_count: u32,
    p_regions: *const vk::BufferImageCopy,
) {
    ffi_guard((), || {
        if region_count == 0 || p_regions.is_null() {
            return;
        }
        // SAFETY: `cb` and `p_regions` validated non-null.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let regs: Vec<CmdBufferImageCopyRegion> =
                unsafe { slice::from_raw_parts(p_regions, region_count as usize) }
                    .iter()
                    .map(|r| CmdBufferImageCopyRegion {
                        buffer_offset: r.buffer_offset,
                        buffer_row_length: r.buffer_row_length,
                        buffer_image_height: r.buffer_image_height,
                        image_subresource: subresource_layers_to_pod(&r.image_subresource),
                        image_offset: [r.image_offset.x, r.image_offset.y, r.image_offset.z],
                        _pad0: 0,
                        image_extent: [
                            r.image_extent.width,
                            r.image_extent.height,
                            r.image_extent.depth,
                        ],
                        _pad1: 0,
                    })
                    .collect();
            cmd.recorder.lock().cmd_copy_image_to_buffer2(
                src_image,
                src_image_layout,
                dst_buffer,
                &regs,
            );
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_copy_image_to_buffer2(
    cb: vk::CommandBuffer,
    p_info: *const vk::CopyImageToBufferInfo2<'_>,
) {
    ffi_guard((), || {
        if p_info.is_null() {
            return;
        }
        // SAFETY: `cb` and `p_info` validated non-null.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let info = unsafe { &*p_info };
            if info.region_count == 0 || info.p_regions.is_null() {
                return;
            }
            let regs: Vec<CmdBufferImageCopyRegion> =
                unsafe { slice::from_raw_parts(info.p_regions, info.region_count as usize) }
                    .iter()
                    .map(|r| CmdBufferImageCopyRegion {
                        buffer_offset: r.buffer_offset,
                        buffer_row_length: r.buffer_row_length,
                        buffer_image_height: r.buffer_image_height,
                        image_subresource: subresource_layers_to_pod(&r.image_subresource),
                        image_offset: [r.image_offset.x, r.image_offset.y, r.image_offset.z],
                        _pad0: 0,
                        image_extent: [
                            r.image_extent.width,
                            r.image_extent.height,
                            r.image_extent.depth,
                        ],
                        _pad1: 0,
                    })
                    .collect();
            cmd.recorder.lock().cmd_copy_image_to_buffer2(
                info.src_image,
                info.src_image_layout,
                info.dst_buffer,
                &regs,
            );
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_blit_image(
    cb: vk::CommandBuffer,
    src_image: vk::Image,
    src_image_layout: vk::ImageLayout,
    dst_image: vk::Image,
    dst_image_layout: vk::ImageLayout,
    region_count: u32,
    p_regions: *const vk::ImageBlit,
    filter: vk::Filter,
) {
    ffi_guard((), || {
        if region_count == 0 || p_regions.is_null() {
            return;
        }
        // SAFETY: `cb` and `p_regions` validated non-null.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let regs: Vec<CmdImageBlitRegion> =
                unsafe { slice::from_raw_parts(p_regions, region_count as usize) }
                    .iter()
                    .map(|r| CmdImageBlitRegion {
                        src_subresource: subresource_layers_to_pod(&r.src_subresource),
                        src_offsets: [
                            [r.src_offsets[0].x, r.src_offsets[0].y, r.src_offsets[0].z],
                            [r.src_offsets[1].x, r.src_offsets[1].y, r.src_offsets[1].z],
                        ],
                        dst_subresource: subresource_layers_to_pod(&r.dst_subresource),
                        dst_offsets: [
                            [r.dst_offsets[0].x, r.dst_offsets[0].y, r.dst_offsets[0].z],
                            [r.dst_offsets[1].x, r.dst_offsets[1].y, r.dst_offsets[1].z],
                        ],
                    })
                    .collect();
            cmd.recorder.lock().cmd_blit_image2(
                src_image,
                src_image_layout,
                dst_image,
                dst_image_layout,
                filter,
                &regs,
            );
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_blit_image2(
    cb: vk::CommandBuffer,
    p_info: *const vk::BlitImageInfo2<'_>,
) {
    ffi_guard((), || {
        if p_info.is_null() {
            return;
        }
        // SAFETY: `cb` and `p_info` validated non-null.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let info = unsafe { &*p_info };
            if info.region_count == 0 || info.p_regions.is_null() {
                return;
            }
            let regs: Vec<CmdImageBlitRegion> =
                unsafe { slice::from_raw_parts(info.p_regions, info.region_count as usize) }
                    .iter()
                    .map(|r| CmdImageBlitRegion {
                        src_subresource: subresource_layers_to_pod(&r.src_subresource),
                        src_offsets: [
                            [r.src_offsets[0].x, r.src_offsets[0].y, r.src_offsets[0].z],
                            [r.src_offsets[1].x, r.src_offsets[1].y, r.src_offsets[1].z],
                        ],
                        dst_subresource: subresource_layers_to_pod(&r.dst_subresource),
                        dst_offsets: [
                            [r.dst_offsets[0].x, r.dst_offsets[0].y, r.dst_offsets[0].z],
                            [r.dst_offsets[1].x, r.dst_offsets[1].y, r.dst_offsets[1].z],
                        ],
                    })
                    .collect();
            cmd.recorder.lock().cmd_blit_image2(
                info.src_image,
                info.src_image_layout,
                info.dst_image,
                info.dst_image_layout,
                info.filter,
                &regs,
            );
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_resolve_image(
    cb: vk::CommandBuffer,
    src_image: vk::Image,
    src_image_layout: vk::ImageLayout,
    dst_image: vk::Image,
    dst_image_layout: vk::ImageLayout,
    region_count: u32,
    p_regions: *const vk::ImageResolve,
) {
    ffi_guard((), || {
        if region_count == 0 || p_regions.is_null() {
            return;
        }
        // SAFETY: `cb` and `p_regions` validated non-null.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let regs: Vec<CmdImageResolveRegion> =
                unsafe { slice::from_raw_parts(p_regions, region_count as usize) }
                    .iter()
                    .map(|r| CmdImageResolveRegion {
                        src_subresource: subresource_layers_to_pod(&r.src_subresource),
                        src_offset: [r.src_offset.x, r.src_offset.y, r.src_offset.z],
                        _pad0: 0,
                        dst_subresource: subresource_layers_to_pod(&r.dst_subresource),
                        dst_offset: [r.dst_offset.x, r.dst_offset.y, r.dst_offset.z],
                        _pad1: 0,
                        extent: [r.extent.width, r.extent.height, r.extent.depth],
                        _pad2: 0,
                    })
                    .collect();
            cmd.recorder.lock().cmd_resolve_image2(
                src_image,
                src_image_layout,
                dst_image,
                dst_image_layout,
                &regs,
            );
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_resolve_image2(
    cb: vk::CommandBuffer,
    p_info: *const vk::ResolveImageInfo2<'_>,
) {
    ffi_guard((), || {
        if p_info.is_null() {
            return;
        }
        // SAFETY: `cb` and `p_info` validated non-null.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let info = unsafe { &*p_info };
            if info.region_count == 0 || info.p_regions.is_null() {
                return;
            }
            let regs: Vec<CmdImageResolveRegion> =
                unsafe { slice::from_raw_parts(info.p_regions, info.region_count as usize) }
                    .iter()
                    .map(|r| CmdImageResolveRegion {
                        src_subresource: subresource_layers_to_pod(&r.src_subresource),
                        src_offset: [r.src_offset.x, r.src_offset.y, r.src_offset.z],
                        _pad0: 0,
                        dst_subresource: subresource_layers_to_pod(&r.dst_subresource),
                        dst_offset: [r.dst_offset.x, r.dst_offset.y, r.dst_offset.z],
                        _pad1: 0,
                        extent: [r.extent.width, r.extent.height, r.extent.depth],
                        _pad2: 0,
                    })
                    .collect();
            cmd.recorder.lock().cmd_resolve_image2(
                info.src_image,
                info.src_image_layout,
                info.dst_image,
                info.dst_image_layout,
                &regs,
            );
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_clear_color_image(
    cb: vk::CommandBuffer,
    image: vk::Image,
    image_layout: vk::ImageLayout,
    p_color: *const vk::ClearColorValue,
    range_count: u32,
    p_ranges: *const vk::ImageSubresourceRange,
) {
    ffi_guard((), || {
        if p_color.is_null() || range_count == 0 || p_ranges.is_null() {
            return;
        }
        // SAFETY: `cb`, `p_color`, and `p_ranges` validated non-null.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let color = clear_color_to_pod(unsafe { &*p_color });
            let ranges: Vec<CmdImageSubresourceRangePod> =
                unsafe { slice::from_raw_parts(p_ranges, range_count as usize) }
                    .iter()
                    .map(subresource_range_to_pod)
                    .collect();
            cmd.recorder
                .lock()
                .cmd_clear_color_image(image, image_layout, color, &ranges);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_clear_depth_stencil_image(
    cb: vk::CommandBuffer,
    image: vk::Image,
    image_layout: vk::ImageLayout,
    p_ds: *const vk::ClearDepthStencilValue,
    range_count: u32,
    p_ranges: *const vk::ImageSubresourceRange,
) {
    ffi_guard((), || {
        if p_ds.is_null() || range_count == 0 || p_ranges.is_null() {
            return;
        }
        // SAFETY: `cb`, `p_ds`, and `p_ranges` validated non-null.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let ds = unsafe { &*p_ds };
            let ranges: Vec<CmdImageSubresourceRangePod> =
                unsafe { slice::from_raw_parts(p_ranges, range_count as usize) }
                    .iter()
                    .map(subresource_range_to_pod)
                    .collect();
            cmd.recorder.lock().cmd_clear_depth_stencil_image(
                image,
                image_layout,
                ds.depth,
                ds.stencil,
                &ranges,
            );
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_clear_attachments(
    cb: vk::CommandBuffer,
    attachment_count: u32,
    p_attachments: *const vk::ClearAttachment,
    rect_count: u32,
    p_rects: *const vk::ClearRect,
) {
    ffi_guard((), || {
        if attachment_count == 0 || p_attachments.is_null() || rect_count == 0 || p_rects.is_null()
        {
            return;
        }
        // SAFETY: `cb` and slices validated non-null.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let atts: Vec<CmdClearAttachmentPod> =
                unsafe { slice::from_raw_parts(p_attachments, attachment_count as usize) }
                    .iter()
                    .map(|a| CmdClearAttachmentPod {
                        aspect_mask: a.aspect_mask.as_raw(),
                        color_attachment: a.color_attachment,
                        clear_value: clear_value_to_pod(&a.clear_value),
                    })
                    .collect();
            let rects: Vec<CmdClearRectPod> =
                unsafe { slice::from_raw_parts(p_rects, rect_count as usize) }
                    .iter()
                    .map(|r| CmdClearRectPod {
                        rect: CmdRect2DPod {
                            x: r.rect.offset.x,
                            y: r.rect.offset.y,
                            width: r.rect.extent.width,
                            height: r.rect.extent.height,
                        },
                        base_array_layer: r.base_array_layer,
                        layer_count: r.layer_count,
                    })
                    .collect();
            cmd.recorder.lock().cmd_clear_attachments(&atts, &rects);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_update_buffer(
    cb: vk::CommandBuffer,
    dst_buffer: vk::Buffer,
    dst_offset: vk::DeviceSize,
    data_size: vk::DeviceSize,
    p_data: *const c_void,
) {
    ffi_guard((), || {
        if data_size == 0 || p_data.is_null() {
            return;
        }
        // SAFETY: `cb` and `p_data` validated non-null.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let bytes = unsafe { slice::from_raw_parts(p_data.cast::<u8>(), data_size as usize) };
            cmd.recorder
                .lock()
                .cmd_update_buffer(dst_buffer, dst_offset, bytes);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_draw_indirect(
    cb: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    draw_count: u32,
    stride: u32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_draw_indirect(buffer, offset, draw_count, stride);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_draw_indexed_indirect(
    cb: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    draw_count: u32,
    stride: u32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_draw_indexed_indirect(buffer, offset, draw_count, stride);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_draw_indirect_count(
    cb: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    count_buffer: vk::Buffer,
    count_buffer_offset: vk::DeviceSize,
    max_draw_count: u32,
    stride: u32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_draw_indirect_count(
                false,
                buffer,
                offset,
                count_buffer,
                count_buffer_offset,
                max_draw_count,
                stride,
            );
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_draw_indexed_indirect_count(
    cb: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    count_buffer: vk::Buffer,
    count_buffer_offset: vk::DeviceSize,
    max_draw_count: u32,
    stride: u32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_draw_indirect_count(
                true,
                buffer,
                offset,
                count_buffer,
                count_buffer_offset,
                max_draw_count,
                stride,
            );
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_dispatch_indirect(
    cb: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_dispatch_indirect(buffer, offset);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_push_descriptor_set_khr(
    cb: vk::CommandBuffer,
    pipeline_bind_point: vk::PipelineBindPoint,
    layout: vk::PipelineLayout,
    set: u32,
    descriptor_write_count: u32,
    p_descriptor_writes: *const vk::WriteDescriptorSet<'_>,
) {
    ffi_guard((), || {
        if descriptor_write_count == 0 || p_descriptor_writes.is_null() {
            return;
        }
        // SAFETY: `cb` and `p_descriptor_writes` validated non-null.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let raw_w = unsafe {
                slice::from_raw_parts(p_descriptor_writes, descriptor_write_count as usize)
            };
            let writes = unsafe { encode_write_descriptor_sets(raw_w) };
            let mut push_storage_ranges: Vec<(HeliosHandle, u64, u64)> = Vec::new();
            for wr in &writes {
                let is_sb = wr.descriptor_type == vk::DescriptorType::STORAGE_BUFFER.as_raw();
                let is_sbd =
                    wr.descriptor_type == vk::DescriptorType::STORAGE_BUFFER_DYNAMIC.as_raw();
                if is_sb || is_sbd {
                    for b in &wr.buffer_infos {
                        if !b.buffer.is_null() {
                            if is_sbd {
                                push_storage_ranges.push((b.buffer, 0, u64::MAX));
                            } else {
                                push_storage_ranges.push((b.buffer, b.offset, b.range));
                            }
                        }
                    }
                }
            }
            let req = UpdateDescriptorSetsReq {
                writes,
                copies: Vec::new(),
            };
            let mut w = BinWriter::with_capacity(128);
            if req.encode(&mut w).is_ok() {
                let mut rec = cmd.recorder.lock();
                rec.gpu_write_ranges.extend_from_slice(&push_storage_ranges);
                rec.cmd_push_descriptor_set(pipeline_bind_point, layout, set, w.as_slice());
            }
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_begin_query(
    cb: vk::CommandBuffer,
    query_pool: vk::QueryPool,
    query: u32,
    flags: vk::QueryControlFlags,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_begin_query(query_pool, query, flags.as_raw());
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_end_query(
    cb: vk::CommandBuffer,
    query_pool: vk::QueryPool,
    query: u32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_end_query(query_pool, query);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_reset_query_pool(
    cb: vk::CommandBuffer,
    query_pool: vk::QueryPool,
    first_query: u32,
    query_count: u32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_reset_query_pool(query_pool, first_query, query_count);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_copy_query_pool_results(
    cb: vk::CommandBuffer,
    query_pool: vk::QueryPool,
    first_query: u32,
    query_count: u32,
    dst_buffer: vk::Buffer,
    dst_offset: vk::DeviceSize,
    stride: vk::DeviceSize,
    flags: vk::QueryResultFlags,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_copy_query_pool_results(
                query_pool,
                first_query,
                query_count,
                dst_buffer,
                dst_offset,
                stride,
                flags.as_raw(),
            );
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_write_timestamp(
    cb: vk::CommandBuffer,
    pipeline_stage: vk::PipelineStageFlags,
    query_pool: vk::QueryPool,
    query: u32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_write_timestamp2(
                vk::PipelineStageFlags2::from_raw(pipeline_stage.as_raw() as u64),
                query_pool,
                query,
            );
        }
    });
}

//! Vulkan 1.0–1.3 command buffer render pass, transfer, draw, push-descriptor, and query entrypoints.

mod draw_queries;

pub(crate) use draw_queries::*;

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

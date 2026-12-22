//! Command buffer clears, buffer updates, indirect draws/dispatch, push descriptors, and queries.

use super::super::*;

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

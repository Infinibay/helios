//! Additional Vulkan 1.0/1.1/1.3 and Zink extension entrypoints.

use super::*;

// ---------------------------------------------------------------------------
// Additional Vulkan 1.0/1.1/1.3 & Zink Extension Entrypoints
// ---------------------------------------------------------------------------

pub(crate) unsafe extern "system" fn vk_get_render_area_granularity(
    _device: vk::Device,
    _render_pass: vk::RenderPass,
    p_granularity: *mut vk::Extent2D,
) {
    ffi_guard((), || {
        if !p_granularity.is_null() {
            // SAFETY: `p_granularity` checked non-null above.
            unsafe {
                *p_granularity = vk::Extent2D {
                    width: 1,
                    height: 1,
                };
            }
        }
    });
}

pub(crate) unsafe extern "system" fn vk_get_device_memory_commitment(
    _device: vk::Device,
    _memory: vk::DeviceMemory,
    p_committed_memory_in_bytes: *mut vk::DeviceSize,
) {
    ffi_guard((), || {
        if !p_committed_memory_in_bytes.is_null() {
            // SAFETY: `p_committed_memory_in_bytes` checked non-null above.
            unsafe {
                *p_committed_memory_in_bytes = 0;
            }
        }
    });
}

pub(crate) unsafe extern "system" fn vk_get_image_subresource_layout2(
    device: vk::Device,
    image: vk::Image,
    p_subresource: *const vk::ImageSubresource2KHR<'_>,
    p_layout: *mut vk::SubresourceLayout2KHR<'_>,
) {
    ffi_guard((), || {
        if p_subresource.is_null() || p_layout.is_null() {
            return;
        }
        // SAFETY: Both pointers verified non-null above.
        let sub = unsafe { &*p_subresource };
        let out = unsafe { &mut *p_layout };
        unsafe {
            vk_get_image_subresource_layout(
                device,
                image,
                &sub.image_subresource,
                &mut out.subresource_layout,
            );
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_dispatch_base(
    command_buffer: vk::CommandBuffer,
    base_group_x: u32,
    base_group_y: u32,
    base_group_z: u32,
    group_count_x: u32,
    group_count_y: u32,
    group_count_z: u32,
) {
    ffi_guard((), || {
        // SAFETY: `command_buffer` is a valid dispatchable `IcdCommandBuffer`.
        if let Some(cmd) = unsafe { cb_ref(command_buffer) } {
            cmd.recorder.lock().cmd_dispatch_base(
                base_group_x,
                base_group_y,
                base_group_z,
                group_count_x,
                group_count_y,
                group_count_z,
            );
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_device_mask(
    _command_buffer: vk::CommandBuffer,
    _mask: u32,
) {
}

unsafe fn extract_dependency_info_barriers(
    dep: &vk::DependencyInfo<'_>,
    mem_out: &mut Vec<CmdMemoryBarrier2Pod>,
    buf_out: &mut Vec<CmdBufferBarrier2Pod>,
    img_out: &mut Vec<CmdImageBarrier2Pod>,
) {
    if dep.memory_barrier_count > 0 && !dep.p_memory_barriers.is_null() {
        // SAFETY: Caller supplies `memory_barrier_count` valid barriers.
        for m in unsafe {
            slice::from_raw_parts(dep.p_memory_barriers, dep.memory_barrier_count as usize)
        } {
            mem_out.push(CmdMemoryBarrier2Pod {
                src_stage_mask: m.src_stage_mask.as_raw(),
                src_access_mask: m.src_access_mask.as_raw(),
                dst_stage_mask: m.dst_stage_mask.as_raw(),
                dst_access_mask: m.dst_access_mask.as_raw(),
            });
        }
    }
    if dep.buffer_memory_barrier_count > 0 && !dep.p_buffer_memory_barriers.is_null() {
        // SAFETY: Caller supplies `buffer_memory_barrier_count` valid barriers.
        for b in unsafe {
            slice::from_raw_parts(
                dep.p_buffer_memory_barriers,
                dep.buffer_memory_barrier_count as usize,
            )
        } {
            buf_out.push(CmdBufferBarrier2Pod {
                src_stage_mask: b.src_stage_mask.as_raw(),
                src_access_mask: b.src_access_mask.as_raw(),
                dst_stage_mask: b.dst_stage_mask.as_raw(),
                dst_access_mask: b.dst_access_mask.as_raw(),
                buffer: HeliosHandle(b.buffer.as_raw()),
                offset: b.offset,
                size: b.size,
                src_queue_family: b.src_queue_family_index,
                dst_queue_family: b.dst_queue_family_index,
            });
        }
    }
    if dep.image_memory_barrier_count > 0 && !dep.p_image_memory_barriers.is_null() {
        // SAFETY: Caller supplies `image_memory_barrier_count` valid barriers.
        for im in unsafe {
            slice::from_raw_parts(
                dep.p_image_memory_barriers,
                dep.image_memory_barrier_count as usize,
            )
        } {
            img_out.push(CmdImageBarrier2Pod {
                src_stage_mask: im.src_stage_mask.as_raw(),
                src_access_mask: im.src_access_mask.as_raw(),
                dst_stage_mask: im.dst_stage_mask.as_raw(),
                dst_access_mask: im.dst_access_mask.as_raw(),
                image: HeliosHandle(im.image.as_raw()),
                old_layout: im.old_layout.as_raw(),
                new_layout: im.new_layout.as_raw(),
                src_queue_family: im.src_queue_family_index,
                dst_queue_family: im.dst_queue_family_index,
                aspect_mask: im.subresource_range.aspect_mask.as_raw(),
                base_mip_level: im.subresource_range.base_mip_level,
                level_count: im.subresource_range.level_count,
                base_array_layer: im.subresource_range.base_array_layer,
                layer_count: im.subresource_range.layer_count,
                _pad: 0,
            });
        }
    }
}

pub(crate) unsafe extern "system" fn vk_cmd_set_event(
    command_buffer: vk::CommandBuffer,
    event: vk::Event,
    stage_mask: vk::PipelineStageFlags,
) {
    ffi_guard((), || {
        // SAFETY: `command_buffer` is a valid dispatchable `IcdCommandBuffer`.
        if let Some(cmd) = unsafe { cb_ref(command_buffer) } {
            let mem = [CmdMemoryBarrier2Pod {
                src_stage_mask: stage_mask.as_raw() as u64,
                src_access_mask: 0,
                dst_stage_mask: 0,
                dst_access_mask: 0,
            }];
            cmd.recorder.lock().cmd_set_event2(event, 0, &mem, &[], &[]);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_reset_event(
    command_buffer: vk::CommandBuffer,
    event: vk::Event,
    stage_mask: vk::PipelineStageFlags,
) {
    ffi_guard((), || {
        // SAFETY: `command_buffer` is a valid dispatchable `IcdCommandBuffer`.
        if let Some(cmd) = unsafe { cb_ref(command_buffer) } {
            cmd.recorder
                .lock()
                .cmd_reset_event2(event, stage_mask.as_raw() as u64);
        }
    });
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe extern "system" fn vk_cmd_wait_events(
    command_buffer: vk::CommandBuffer,
    event_count: u32,
    p_events: *const vk::Event,
    src_stage_mask: vk::PipelineStageFlags,
    dst_stage_mask: vk::PipelineStageFlags,
    memory_barrier_count: u32,
    p_memory_barriers: *const vk::MemoryBarrier<'_>,
    buffer_memory_barrier_count: u32,
    p_buffer_memory_barriers: *const vk::BufferMemoryBarrier<'_>,
    image_memory_barrier_count: u32,
    p_image_memory_barriers: *const vk::ImageMemoryBarrier<'_>,
) {
    ffi_guard((), || {
        if event_count == 0 || p_events.is_null() {
            return;
        }
        // SAFETY: `command_buffer` is a valid dispatchable `IcdCommandBuffer`.
        let Some(cmd) = (unsafe { cb_ref(command_buffer) }) else {
            return;
        };
        // SAFETY: Caller supplies `event_count` valid events.
        let events = unsafe { slice::from_raw_parts(p_events, event_count as usize) };
        let src_s = src_stage_mask.as_raw() as u64;
        let dst_s = dst_stage_mask.as_raw() as u64;

        let mut mems = Vec::new();
        if memory_barrier_count > 0 && !p_memory_barriers.is_null() {
            for m in
                unsafe { slice::from_raw_parts(p_memory_barriers, memory_barrier_count as usize) }
            {
                mems.push(CmdMemoryBarrier2Pod {
                    src_stage_mask: src_s,
                    src_access_mask: m.src_access_mask.as_raw() as u64,
                    dst_stage_mask: dst_s,
                    dst_access_mask: m.dst_access_mask.as_raw() as u64,
                });
            }
        }
        let mut bufs = Vec::new();
        if buffer_memory_barrier_count > 0 && !p_buffer_memory_barriers.is_null() {
            for b in unsafe {
                slice::from_raw_parts(
                    p_buffer_memory_barriers,
                    buffer_memory_barrier_count as usize,
                )
            } {
                bufs.push(CmdBufferBarrier2Pod {
                    src_stage_mask: src_s,
                    src_access_mask: b.src_access_mask.as_raw() as u64,
                    dst_stage_mask: dst_s,
                    dst_access_mask: b.dst_access_mask.as_raw() as u64,
                    buffer: HeliosHandle(b.buffer.as_raw()),
                    offset: b.offset,
                    size: b.size,
                    src_queue_family: b.src_queue_family_index,
                    dst_queue_family: b.dst_queue_family_index,
                });
            }
        }
        let mut imgs = Vec::new();
        if image_memory_barrier_count > 0 && !p_image_memory_barriers.is_null() {
            for im in unsafe {
                slice::from_raw_parts(p_image_memory_barriers, image_memory_barrier_count as usize)
            } {
                imgs.push(CmdImageBarrier2Pod {
                    src_stage_mask: src_s,
                    src_access_mask: im.src_access_mask.as_raw() as u64,
                    dst_stage_mask: dst_s,
                    dst_access_mask: im.dst_access_mask.as_raw() as u64,
                    image: HeliosHandle(im.image.as_raw()),
                    old_layout: im.old_layout.as_raw(),
                    new_layout: im.new_layout.as_raw(),
                    src_queue_family: im.src_queue_family_index,
                    dst_queue_family: im.dst_queue_family_index,
                    aspect_mask: im.subresource_range.aspect_mask.as_raw(),
                    base_mip_level: im.subresource_range.base_mip_level,
                    level_count: im.subresource_range.level_count,
                    base_array_layer: im.subresource_range.base_array_layer,
                    layer_count: im.subresource_range.layer_count,
                    _pad: 0,
                });
            }
        }
        if mems.is_empty() && bufs.is_empty() && imgs.is_empty() {
            mems.push(CmdMemoryBarrier2Pod {
                src_stage_mask: src_s,
                src_access_mask: 0,
                dst_stage_mask: dst_s,
                dst_access_mask: 0,
            });
        }
        cmd.recorder
            .lock()
            .cmd_wait_events2(events, 0, &mems, &bufs, &imgs);
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_event2(
    command_buffer: vk::CommandBuffer,
    event: vk::Event,
    p_dependency_info: *const vk::DependencyInfo<'_>,
) {
    ffi_guard((), || {
        if p_dependency_info.is_null() {
            return;
        }
        // SAFETY: `command_buffer` and `p_dependency_info` validated non-null.
        let Some(cmd) = (unsafe { cb_ref(command_buffer) }) else {
            return;
        };
        let dep = unsafe { &*p_dependency_info };
        let (mut mems, mut bufs, mut imgs) = (Vec::new(), Vec::new(), Vec::new());
        unsafe { extract_dependency_info_barriers(dep, &mut mems, &mut bufs, &mut imgs) };
        cmd.recorder.lock().cmd_set_event2(
            event,
            dep.dependency_flags.as_raw(),
            &mems,
            &bufs,
            &imgs,
        );
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_reset_event2(
    command_buffer: vk::CommandBuffer,
    event: vk::Event,
    stage_mask: vk::PipelineStageFlags2,
) {
    ffi_guard((), || {
        // SAFETY: `command_buffer` is a valid dispatchable `IcdCommandBuffer`.
        if let Some(cmd) = unsafe { cb_ref(command_buffer) } {
            cmd.recorder
                .lock()
                .cmd_reset_event2(event, stage_mask.as_raw());
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_wait_events2(
    command_buffer: vk::CommandBuffer,
    event_count: u32,
    p_events: *const vk::Event,
    p_dependency_infos: *const vk::DependencyInfo<'_>,
) {
    ffi_guard((), || {
        if event_count == 0 || p_events.is_null() || p_dependency_infos.is_null() {
            return;
        }
        // SAFETY: `command_buffer` is a valid dispatchable `IcdCommandBuffer`.
        let Some(cmd) = (unsafe { cb_ref(command_buffer) }) else {
            return;
        };
        // SAFETY: Caller supplies `event_count` events and `event_count` dependency infos.
        let events = unsafe { slice::from_raw_parts(p_events, event_count as usize) };
        let deps = unsafe { slice::from_raw_parts(p_dependency_infos, event_count as usize) };
        let mut rec = cmd.recorder.lock();
        // Record each `(event[i], dep[i])` preserving exact per-event dependency flags and barriers!
        for (ev, dep) in events.iter().zip(deps.iter()) {
            let (mut mems, mut bufs, mut imgs) = (Vec::new(), Vec::new(), Vec::new());
            unsafe { extract_dependency_info_barriers(dep, &mut mems, &mut bufs, &mut imgs) };
            rec.cmd_wait_events2(
                std::slice::from_ref(ev),
                dep.dependency_flags.as_raw(),
                &mems,
                &bufs,
                &imgs,
            );
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_line_stipple(
    command_buffer: vk::CommandBuffer,
    line_stipple_factor: u32,
    line_stipple_pattern: u16,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(command_buffer) } {
            cmd.recorder
                .lock()
                .cmd_set_line_stipple(line_stipple_factor, line_stipple_pattern);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_line_stipple_enable_ext(
    command_buffer: vk::CommandBuffer,
    stippled_line_enable: vk::Bool32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(command_buffer) } {
            cmd.recorder
                .lock()
                .cmd_set_line_stipple_enable(stippled_line_enable != vk::FALSE);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_depth_clip_negative_one_to_one_ext(
    command_buffer: vk::CommandBuffer,
    negative_one_to_one: vk::Bool32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(command_buffer) } {
            cmd.recorder
                .lock()
                .cmd_set_depth_clip_negative_one_to_one(negative_one_to_one != vk::FALSE);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_tessellation_domain_origin_ext(
    command_buffer: vk::CommandBuffer,
    domain_origin: vk::TessellationDomainOrigin,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(command_buffer) } {
            cmd.recorder
                .lock()
                .cmd_set_tessellation_domain_origin(domain_origin.as_raw());
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_rasterization_stream_ext(
    command_buffer: vk::CommandBuffer,
    rasterization_stream: u32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(command_buffer) } {
            cmd.recorder
                .lock()
                .cmd_set_rasterization_stream(rasterization_stream);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_bool_noop(
    _command_buffer: vk::CommandBuffer,
    _enable: vk::Bool32,
) {
}

pub(crate) unsafe extern "system" fn vk_cmd_set_u32_noop(
    _command_buffer: vk::CommandBuffer,
    _val: u32,
) {
}

pub(crate) unsafe extern "system" fn vk_cmd_set_f32_noop(
    _command_buffer: vk::CommandBuffer,
    _val: f32,
) {
}

pub(crate) unsafe extern "system" fn vk_cmd_set_color_blend_advanced_noop(
    _command_buffer: vk::CommandBuffer,
    _first_attachment: u32,
    _attachment_count: u32,
    _p_color_blend_advanced: *const c_void,
) {
}

pub(crate) unsafe extern "system" fn vk_cmd_begin_conditional_rendering_noop(
    _command_buffer: vk::CommandBuffer,
    _p_conditional_rendering_begin: *const c_void,
) {
}

pub(crate) unsafe extern "system" fn vk_cmd_end_conditional_rendering_noop(
    _command_buffer: vk::CommandBuffer,
) {
}

pub(crate) unsafe extern "system" fn vk_cmd_bind_transform_feedback_buffers(
    command_buffer: vk::CommandBuffer,
    first_binding: u32,
    binding_count: u32,
    p_buffers: *const vk::Buffer,
    p_offsets: *const vk::DeviceSize,
    p_sizes: *const vk::DeviceSize,
) {
    ffi_guard((), || {
        if binding_count == 0 || p_buffers.is_null() || p_offsets.is_null() {
            return;
        }
        let Some(cmd) = (unsafe { cb_ref(command_buffer) }) else {
            return;
        };
        let n = (binding_count as usize).min(32);
        // SAFETY: Caller supplies `binding_count` buffers/offsets (and optional sizes).
        let raw_bufs = unsafe { std::slice::from_raw_parts(p_buffers, n) };
        let offsets = unsafe { std::slice::from_raw_parts(p_offsets, n) };
        let sizes: &[u64] = if p_sizes.is_null() {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(p_sizes, n) }
        };
        let handles: Vec<HeliosHandle> =
            raw_bufs.iter().map(|b| HeliosHandle(b.as_raw())).collect();
        cmd.recorder.lock().cmd_bind_transform_feedback_buffers(
            first_binding,
            &handles,
            offsets,
            sizes,
        );
    })
}

pub(crate) unsafe extern "system" fn vk_cmd_begin_transform_feedback(
    command_buffer: vk::CommandBuffer,
    first_counter_buffer: u32,
    counter_buffer_count: u32,
    p_counter_buffers: *const vk::Buffer,
    p_counter_buffer_offsets: *const vk::DeviceSize,
) {
    ffi_guard((), || {
        let Some(cmd) = (unsafe { cb_ref(command_buffer) }) else {
            return;
        };
        let n = if p_counter_buffers.is_null() {
            0
        } else {
            (counter_buffer_count as usize).min(32)
        };
        let handles: Vec<HeliosHandle> = if n > 0 {
            // SAFETY: Caller supplies `counter_buffer_count` buffer handles.
            unsafe { std::slice::from_raw_parts(p_counter_buffers, n) }
                .iter()
                .map(|b| HeliosHandle(b.as_raw()))
                .collect()
        } else {
            Vec::new()
        };
        let offsets: &[u64] = if n > 0 && !p_counter_buffer_offsets.is_null() {
            // SAFETY: Caller supplies `counter_buffer_count` offsets.
            unsafe { std::slice::from_raw_parts(p_counter_buffer_offsets, n) }
        } else {
            &[]
        };
        cmd.recorder
            .lock()
            .cmd_begin_transform_feedback(first_counter_buffer, &handles, offsets);
    })
}

pub(crate) unsafe extern "system" fn vk_cmd_end_transform_feedback(
    command_buffer: vk::CommandBuffer,
    first_counter_buffer: u32,
    counter_buffer_count: u32,
    p_counter_buffers: *const vk::Buffer,
    p_counter_buffer_offsets: *const vk::DeviceSize,
) {
    ffi_guard((), || {
        let Some(cmd) = (unsafe { cb_ref(command_buffer) }) else {
            return;
        };
        let n = if p_counter_buffers.is_null() {
            0
        } else {
            (counter_buffer_count as usize).min(32)
        };
        let handles: Vec<HeliosHandle> = if n > 0 {
            // SAFETY: Caller supplies `counter_buffer_count` buffer handles.
            unsafe { std::slice::from_raw_parts(p_counter_buffers, n) }
                .iter()
                .map(|b| HeliosHandle(b.as_raw()))
                .collect()
        } else {
            Vec::new()
        };
        let offsets: &[u64] = if n > 0 && !p_counter_buffer_offsets.is_null() {
            // SAFETY: Caller supplies `counter_buffer_count` offsets.
            unsafe { std::slice::from_raw_parts(p_counter_buffer_offsets, n) }
        } else {
            &[]
        };
        cmd.recorder
            .lock()
            .cmd_end_transform_feedback(first_counter_buffer, &handles, offsets);
    })
}

pub(crate) unsafe extern "system" fn vk_cmd_begin_query_indexed(
    command_buffer: vk::CommandBuffer,
    query_pool: vk::QueryPool,
    query: u32,
    flags: vk::QueryControlFlags,
    index: u32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(command_buffer) } {
            cmd.recorder
                .lock()
                .cmd_begin_query_indexed(query_pool, query, flags.as_raw(), index);
        }
    })
}

pub(crate) unsafe extern "system" fn vk_cmd_end_query_indexed(
    command_buffer: vk::CommandBuffer,
    query_pool: vk::QueryPool,
    query: u32,
    index: u32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(command_buffer) } {
            cmd.recorder
                .lock()
                .cmd_end_query_indexed(query_pool, query, index);
        }
    })
}

pub(crate) unsafe extern "system" fn vk_cmd_draw_indirect_byte_count(
    command_buffer: vk::CommandBuffer,
    instance_count: u32,
    first_instance: u32,
    counter_buffer: vk::Buffer,
    counter_buffer_offset: vk::DeviceSize,
    counter_offset: u32,
    vertex_stride: u32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(command_buffer) } {
            cmd.recorder.lock().cmd_draw_indirect_byte_count(
                instance_count,
                first_instance,
                counter_buffer,
                counter_buffer_offset,
                counter_offset,
                vertex_stride,
            );
        }
    })
}

#[inline]
pub(crate) fn stage_flags_to_bind_points(
    stage_flags: vk::ShaderStageFlags,
) -> ([vk::PipelineBindPoint; 2], usize) {
    let has_compute = stage_flags.contains(vk::ShaderStageFlags::COMPUTE);
    let has_graphics = stage_flags.intersects(
        vk::ShaderStageFlags::ALL_GRAPHICS
            | vk::ShaderStageFlags::TASK_EXT
            | vk::ShaderStageFlags::MESH_EXT,
    );
    if has_graphics && has_compute {
        (
            [
                vk::PipelineBindPoint::GRAPHICS,
                vk::PipelineBindPoint::COMPUTE,
            ],
            2,
        )
    } else if has_compute {
        (
            [
                vk::PipelineBindPoint::COMPUTE,
                vk::PipelineBindPoint::COMPUTE,
            ],
            1,
        )
    } else {
        (
            [
                vk::PipelineBindPoint::GRAPHICS,
                vk::PipelineBindPoint::GRAPHICS,
            ],
            1,
        )
    }
}

pub(crate) unsafe extern "system" fn vk_cmd_bind_descriptor_sets2(
    command_buffer: vk::CommandBuffer,
    p_bind_descriptor_sets_info: *const vk::BindDescriptorSetsInfoKHR<'_>,
) {
    ffi_guard((), || {
        if p_bind_descriptor_sets_info.is_null() {
            return;
        }
        // SAFETY: `p_bind_descriptor_sets_info` checked non-null above.
        let info = unsafe { &*p_bind_descriptor_sets_info };
        let (bps, count) = stage_flags_to_bind_points(info.stage_flags);
        for &bp in &bps[..count] {
            // SAFETY: Delegates to `vk_cmd_bind_descriptor_sets`.
            unsafe {
                crate::vk_cmd_bind_descriptor_sets(
                    command_buffer,
                    bp,
                    info.layout,
                    info.first_set,
                    info.descriptor_set_count,
                    info.p_descriptor_sets,
                    info.dynamic_offset_count,
                    info.p_dynamic_offsets,
                );
            }
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_push_constants2(
    command_buffer: vk::CommandBuffer,
    p_push_constants_info: *const vk::PushConstantsInfoKHR<'_>,
) {
    ffi_guard((), || {
        if p_push_constants_info.is_null() {
            return;
        }
        // SAFETY: `p_push_constants_info` checked non-null above.
        let info = unsafe { &*p_push_constants_info };
        // SAFETY: Delegates to `vk_cmd_push_constants`.
        unsafe {
            crate::vk_cmd_push_constants(
                command_buffer,
                info.layout,
                info.stage_flags,
                info.offset,
                info.size,
                info.p_values,
            );
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_push_descriptor_set2(
    command_buffer: vk::CommandBuffer,
    p_push_descriptor_set_info: *const vk::PushDescriptorSetInfoKHR<'_>,
) {
    ffi_guard((), || {
        if p_push_descriptor_set_info.is_null() {
            return;
        }
        // SAFETY: `p_push_descriptor_set_info` checked non-null above.
        let info = unsafe { &*p_push_descriptor_set_info };
        let (bps, count) = stage_flags_to_bind_points(info.stage_flags);
        for &bp in &bps[..count] {
            // SAFETY: Delegates to `vk_cmd_push_descriptor_set_khr`.
            unsafe {
                vk_cmd_push_descriptor_set_khr(
                    command_buffer,
                    bp,
                    info.layout,
                    info.set,
                    info.descriptor_write_count,
                    info.p_descriptor_writes,
                );
            }
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_push_descriptor_set_with_template2(
    command_buffer: vk::CommandBuffer,
    p_push_descriptor_set_with_template_info: *const vk::PushDescriptorSetWithTemplateInfoKHR<'_>,
) {
    ffi_guard((), || {
        if p_push_descriptor_set_with_template_info.is_null() {
            return;
        }
        // SAFETY: `p_push_descriptor_set_with_template_info` checked non-null above.
        let info = unsafe { &*p_push_descriptor_set_with_template_info };
        // SAFETY: Delegates to `vk_cmd_push_descriptor_set_with_template`.
        unsafe {
            vk_cmd_push_descriptor_set_with_template(
                command_buffer,
                info.descriptor_update_template,
                info.layout,
                info.set,
                info.p_data,
            );
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_rendering_attachment_locations(
    _command_buffer: vk::CommandBuffer,
    _p_location_info: *const vk::RenderingAttachmentLocationInfoKHR<'_>,
) {
}

pub(crate) unsafe extern "system" fn vk_cmd_set_rendering_input_attachment_indices(
    _command_buffer: vk::CommandBuffer,
    _p_input_attachment_index_info: *const vk::RenderingInputAttachmentIndexInfoKHR<'_>,
) {
}

//! Transform feedback, maintenance6 bind/push2, and dynamic rendering local read entrypoints.

use super::super::*;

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

const RT_SHADER_STAGES: vk::ShaderStageFlags = vk::ShaderStageFlags::from_raw(
    vk::ShaderStageFlags::RAYGEN_KHR.as_raw()
        | vk::ShaderStageFlags::ANY_HIT_KHR.as_raw()
        | vk::ShaderStageFlags::CLOSEST_HIT_KHR.as_raw()
        | vk::ShaderStageFlags::MISS_KHR.as_raw()
        | vk::ShaderStageFlags::INTERSECTION_KHR.as_raw()
        | vk::ShaderStageFlags::CALLABLE_KHR.as_raw(),
);

#[inline]
pub(crate) fn stage_flags_to_bind_points_with_rt(
    stage_flags: vk::ShaderStageFlags,
    rt_pipeline_enabled: bool,
) -> ([vk::PipelineBindPoint; 3], usize) {
    let has_compute = stage_flags.contains(vk::ShaderStageFlags::COMPUTE);
    let has_graphics = stage_flags.intersects(
        vk::ShaderStageFlags::ALL_GRAPHICS
            | vk::ShaderStageFlags::TASK_EXT
            | vk::ShaderStageFlags::MESH_EXT,
    );
    let is_all = stage_flags == vk::ShaderStageFlags::ALL;
    let has_rt = if is_all {
        rt_pipeline_enabled
    } else {
        stage_flags.intersects(RT_SHADER_STAGES)
    };

    let mut out = [vk::PipelineBindPoint::GRAPHICS; 3];
    let mut n = 0usize;
    if has_graphics {
        out[n] = vk::PipelineBindPoint::GRAPHICS;
        n += 1;
    }
    if has_compute {
        out[n] = vk::PipelineBindPoint::COMPUTE;
        n += 1;
    }
    if has_rt {
        out[n] = vk::PipelineBindPoint::RAY_TRACING_KHR;
        n += 1;
    }
    if n == 0 {
        out[0] = vk::PipelineBindPoint::GRAPHICS;
        n = 1;
    }
    (out, n)
}

#[inline]
#[allow(dead_code)]
pub(crate) fn stage_flags_to_bind_points(
    stage_flags: vk::ShaderStageFlags,
) -> ([vk::PipelineBindPoint; 3], usize) {
    stage_flags_to_bind_points_with_rt(stage_flags, false)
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
        let rt_enabled = unsafe { cb_ref(command_buffer) }
            .is_some_and(|cmd| cmd.dev.snapshot.ray_tracing.supports_ray_tracing_pipeline);
        let (bps, count) = stage_flags_to_bind_points_with_rt(info.stage_flags, rt_enabled);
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
        let rt_enabled = unsafe { cb_ref(command_buffer) }
            .is_some_and(|cmd| cmd.dev.snapshot.ray_tracing.supports_ray_tracing_pipeline);
        let (bps, count) = stage_flags_to_bind_points_with_rt(info.stage_flags, rt_enabled);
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
    command_buffer: vk::CommandBuffer,
    p_location_info: *const vk::RenderingAttachmentLocationInfoKHR<'_>,
) {
    ffi_guard((), || {
        if p_location_info.is_null() {
            return;
        }
        if let Some(cmd) = unsafe { cb_ref(command_buffer) } {
            // SAFETY: `p_location_info` checked non-null above.
            let info = unsafe { &*p_location_info };
            let locs = if info.p_color_attachment_locations.is_null() {
                None
            } else if info.color_attachment_count == 0 {
                Some(&[][..])
            } else {
                Some(unsafe {
                    slice::from_raw_parts(
                        info.p_color_attachment_locations,
                        info.color_attachment_count as usize,
                    )
                })
            };
            cmd.recorder
                .lock()
                .cmd_set_rendering_attachment_locations(locs);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_rendering_input_attachment_indices(
    command_buffer: vk::CommandBuffer,
    p_input_attachment_index_info: *const vk::RenderingInputAttachmentIndexInfoKHR<'_>,
) {
    ffi_guard((), || {
        if p_input_attachment_index_info.is_null() {
            return;
        }
        if let Some(cmd) = unsafe { cb_ref(command_buffer) } {
            // SAFETY: `p_input_attachment_index_info` checked non-null above.
            let info = unsafe { &*p_input_attachment_index_info };
            let has_color = !info.p_color_attachment_input_indices.is_null();
            let color_indices = if has_color && info.color_attachment_count > 0 {
                unsafe {
                    slice::from_raw_parts(
                        info.p_color_attachment_input_indices,
                        info.color_attachment_count as usize,
                    )
                }
            } else {
                &[]
            };
            let depth_index = if !info.p_depth_input_attachment_index.is_null() {
                Some(unsafe { *info.p_depth_input_attachment_index })
            } else {
                None
            };
            let stencil_index = if !info.p_stencil_input_attachment_index.is_null() {
                Some(unsafe { *info.p_stencil_input_attachment_index })
            } else {
                None
            };
            cmd.recorder
                .lock()
                .cmd_set_rendering_input_attachment_indices(
                    has_color,
                    color_indices,
                    depth_index,
                    stencil_index,
                );
        }
    });
}

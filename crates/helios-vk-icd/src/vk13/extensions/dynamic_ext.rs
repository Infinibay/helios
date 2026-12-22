//! Line stipple, EDS3 extended setters, conditional rendering, VRS, mesh shaders, and calibrated timestamps.

use super::super::*;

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

pub(crate) unsafe extern "system" fn vk_cmd_set_conservative_rasterization_mode_ext(
    command_buffer: vk::CommandBuffer,
    conservative_rasterization_mode: vk::ConservativeRasterizationModeEXT,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(command_buffer) } {
            cmd.recorder
                .lock()
                .cmd_set_conservative_rasterization_mode(conservative_rasterization_mode.as_raw());
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_extra_primitive_overestimation_size_ext(
    command_buffer: vk::CommandBuffer,
    extra_primitive_overestimation_size: f32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(command_buffer) } {
            cmd.recorder
                .lock()
                .cmd_set_extra_primitive_overestimation_size(extra_primitive_overestimation_size);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_color_blend_advanced_noop(
    _command_buffer: vk::CommandBuffer,
    _first_attachment: u32,
    _attachment_count: u32,
    _p_color_blend_advanced: *const c_void,
) {
}

pub(crate) unsafe extern "system" fn vk_cmd_begin_conditional_rendering_ext(
    command_buffer: vk::CommandBuffer,
    p_conditional_rendering_begin: *const vk::ConditionalRenderingBeginInfoEXT<'_>,
) {
    ffi_guard((), || {
        if p_conditional_rendering_begin.is_null() {
            return;
        }
        if let Some(cmd) = unsafe { cb_ref(command_buffer) } {
            // SAFETY: `p_conditional_rendering_begin` checked non-null above.
            let info = unsafe { &*p_conditional_rendering_begin };
            cmd.recorder.lock().cmd_begin_conditional_rendering(
                info.buffer,
                info.offset,
                info.flags.as_raw(),
            );
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_end_conditional_rendering_ext(
    command_buffer: vk::CommandBuffer,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(command_buffer) } {
            cmd.recorder.lock().cmd_end_conditional_rendering();
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_fragment_shading_rate_khr(
    command_buffer: vk::CommandBuffer,
    p_fragment_size: *const vk::Extent2D,
    combiner_ops: *const vk::FragmentShadingRateCombinerOpKHR,
) {
    ffi_guard((), || {
        if p_fragment_size.is_null() || combiner_ops.is_null() {
            return;
        }
        if let Some(cmd) = unsafe { cb_ref(command_buffer) } {
            // SAFETY: Pointers checked non-null; `combiner_ops` is a 2-element C array.
            let sz = unsafe { *p_fragment_size };
            let ops = unsafe { [(*combiner_ops).as_raw(), (*combiner_ops.add(1)).as_raw()] };
            cmd.recorder
                .lock()
                .cmd_set_fragment_shading_rate(sz.width, sz.height, ops);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_draw_mesh_tasks_ext(
    command_buffer: vk::CommandBuffer,
    group_count_x: u32,
    group_count_y: u32,
    group_count_z: u32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(command_buffer) } {
            cmd.recorder
                .lock()
                .cmd_draw_mesh_tasks(group_count_x, group_count_y, group_count_z);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_draw_mesh_tasks_indirect_ext(
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    draw_count: u32,
    stride: u32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(command_buffer) } {
            cmd.recorder
                .lock()
                .cmd_draw_mesh_tasks_indirect(buffer, offset, draw_count, stride);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_draw_mesh_tasks_indirect_count_ext(
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    count_buffer: vk::Buffer,
    count_buffer_offset: vk::DeviceSize,
    max_draw_count: u32,
    stride: u32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(command_buffer) } {
            cmd.recorder.lock().cmd_draw_mesh_tasks_indirect_count(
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

pub(crate) unsafe extern "system" fn vk_get_calibrated_timestamps(
    device: vk::Device,
    timestamp_count: u32,
    p_timestamp_infos: *const vk::CalibratedTimestampInfoKHR<'_>,
    p_timestamps: *mut u64,
    p_max_deviation: *mut u64,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if timestamp_count == 0 {
            if !p_max_deviation.is_null() {
                unsafe {
                    *p_max_deviation = 0;
                }
            }
            return vk::Result::SUCCESS;
        }
        if p_timestamp_infos.is_null() || p_timestamps.is_null() || p_max_deviation.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: Caller supplies `timestamp_count` infos.
        let domains: Vec<i32> =
            unsafe { slice::from_raw_parts(p_timestamp_infos, timestamp_count as usize) }
                .iter()
                .map(|i| i.time_domain.as_raw())
                .collect();
        let mut w = BinWriter::with_capacity(16 + domains.len() * 4);
        if (GetCalibratedTimestampsReq {
            time_domains: domains,
        })
        .encode(&mut w)
        .is_err()
        {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let q = dev.transport.select_thread_queue();
        let Ok((_, bytes)) = dev.transport.call_sync_on_queue(
            q,
            OP_VK_GET_CALIBRATED_TIMESTAMPS,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let Ok(resp) = GetCalibratedTimestampsResp::decode(&mut BinReader::new(&bytes)) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let vr = vk::Result::from_raw(resp.vk_result);
        if vr != vk::Result::SUCCESS {
            return vr;
        }
        let n = (timestamp_count as usize).min(resp.timestamps.len());
        unsafe {
            ptr::copy_nonoverlapping(resp.timestamps.as_ptr(), p_timestamps, n);
            *p_max_deviation = resp.max_deviation;
        }
        vk::Result::SUCCESS
    })
}

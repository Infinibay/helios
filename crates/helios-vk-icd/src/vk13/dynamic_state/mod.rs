//! Dynamic state setters (core + EDS1/2/3), vertex/index bind2, device memory reqs, and private data.

mod device_queries;

pub(crate) use device_queries::*;

use super::*;

// ---------------------------------------------------------------------------
// Dynamic State Entrypoints (Core + EDS1 / EDS2 / EDS3)
// ---------------------------------------------------------------------------

pub(crate) unsafe extern "system" fn vk_cmd_set_blend_constants(
    cb: vk::CommandBuffer,
    blend_constants: *const [f32; 4],
) {
    ffi_guard((), || {
        if blend_constants.is_null() {
            return;
        }
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_blend_constants(unsafe { *blend_constants });
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_line_width(cb: vk::CommandBuffer, line_width: f32) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_set_line_width(line_width);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_depth_bias(
    cb: vk::CommandBuffer,
    constant_factor: f32,
    clamp: f32,
    slope_factor: f32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_depth_bias(constant_factor, clamp, slope_factor);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_depth_bounds(
    cb: vk::CommandBuffer,
    min_depth_bounds: f32,
    max_depth_bounds: f32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_depth_bounds(min_depth_bounds, max_depth_bounds);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_stencil_compare_mask(
    cb: vk::CommandBuffer,
    face_mask: vk::StencilFaceFlags,
    compare_mask: u32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_stencil_mask_ref(face_mask.as_raw(), compare_mask, 0);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_stencil_write_mask(
    cb: vk::CommandBuffer,
    face_mask: vk::StencilFaceFlags,
    write_mask: u32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_stencil_mask_ref(face_mask.as_raw(), write_mask, 1);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_stencil_reference(
    cb: vk::CommandBuffer,
    face_mask: vk::StencilFaceFlags,
    reference: u32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_stencil_mask_ref(face_mask.as_raw(), reference, 2);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_viewport_with_count(
    cb: vk::CommandBuffer,
    viewport_count: u32,
    p_viewports: *const vk::Viewport,
) {
    ffi_guard((), || {
        if viewport_count == 0 || p_viewports.is_null() {
            return;
        }
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let vps = unsafe { slice::from_raw_parts(p_viewports, viewport_count as usize) };
            cmd.recorder.lock().cmd_set_viewports_raw(0xFFFF, vps);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_scissor_with_count(
    cb: vk::CommandBuffer,
    scissor_count: u32,
    p_scissors: *const vk::Rect2D,
) {
    ffi_guard((), || {
        if scissor_count == 0 || p_scissors.is_null() {
            return;
        }
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let scs = unsafe { slice::from_raw_parts(p_scissors, scissor_count as usize) };
            cmd.recorder.lock().cmd_set_scissors_raw(0xFFFF, scs);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_cull_mode(
    cb: vk::CommandBuffer,
    cull_mode: vk::CullModeFlags,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_cull_front_topology(0, cull_mode.as_raw());
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_front_face(
    cb: vk::CommandBuffer,
    front_face: vk::FrontFace,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_cull_front_topology(1, front_face.as_raw() as u32);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_primitive_topology(
    cb: vk::CommandBuffer,
    topology: vk::PrimitiveTopology,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_cull_front_topology(2, topology.as_raw() as u32);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_depth_test_enable(
    cb: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_depth_stencil_enable_ops(0, enable, 0, 0, 0, 0);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_depth_write_enable(
    cb: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_depth_stencil_enable_ops(1, enable, 0, 0, 0, 0);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_depth_compare_op(
    cb: vk::CommandBuffer,
    compare_op: vk::CompareOp,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_set_depth_stencil_enable_ops(
                2,
                compare_op.as_raw() as u32,
                0,
                0,
                0,
                0,
            );
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_depth_bounds_test_enable(
    cb: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_depth_stencil_enable_ops(3, enable, 0, 0, 0, 0);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_stencil_test_enable(
    cb: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_depth_stencil_enable_ops(4, enable, 0, 0, 0, 0);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_stencil_op(
    cb: vk::CommandBuffer,
    face_mask: vk::StencilFaceFlags,
    fail_op: vk::StencilOp,
    pass_op: vk::StencilOp,
    depth_fail_op: vk::StencilOp,
    compare_op: vk::CompareOp,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_set_depth_stencil_enable_ops(
                5,
                face_mask.as_raw(),
                fail_op.as_raw(),
                pass_op.as_raw(),
                depth_fail_op.as_raw(),
                compare_op.as_raw(),
            );
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_rasterizer_discard_enable(
    cb: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_set_eds2_state(0, enable);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_depth_bias_enable(
    cb: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_set_eds2_state(1, enable);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_primitive_restart_enable(
    cb: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_set_eds2_state(2, enable);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_polygon_mode_ext(
    cb: vk::CommandBuffer,
    mode: vk::PolygonMode,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_u32_state(cmd_op::SET_POLYGON_MODE, mode.as_raw() as u32);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_rasterization_samples_ext(
    cb: vk::CommandBuffer,
    samples: vk::SampleCountFlags,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_u32_state(cmd_op::SET_RASTERIZATION_SAMPLES, samples.as_raw());
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_alpha_to_coverage_enable_ext(
    cb: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_u32_state(cmd_op::SET_ALPHA_TO_COVERAGE_ENABLE, enable);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_alpha_to_one_enable_ext(
    cb: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_u32_state(cmd_op::SET_ALPHA_TO_ONE_ENABLE, enable);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_logic_op_enable_ext(
    cb: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_u32_state(cmd_op::SET_LOGIC_OP_ENABLE, enable);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_depth_clamp_enable_ext(
    cb: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_u32_state(cmd_op::SET_DEPTH_CLAMP_ENABLE, enable);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_depth_clip_enable_ext(
    cb: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_u32_state(cmd_op::SET_DEPTH_CLIP_ENABLE, enable);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_provoking_vertex_mode_ext(
    cb: vk::CommandBuffer,
    mode: vk::ProvokingVertexModeEXT,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_u32_state(cmd_op::SET_PROVOKING_VERTEX_MODE, mode.as_raw() as u32);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_line_rasterization_mode_ext(
    cb: vk::CommandBuffer,
    mode: vk::LineRasterizationModeEXT,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_u32_state(cmd_op::SET_LINE_RASTERIZATION_MODE, mode.as_raw() as u32);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_color_blend_enable_ext(
    cb: vk::CommandBuffer,
    first_attachment: u32,
    attachment_count: u32,
    p_enables: *const vk::Bool32,
) {
    ffi_guard((), || {
        if attachment_count == 0 || p_enables.is_null() {
            return;
        }
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let enables = unsafe { slice::from_raw_parts(p_enables, attachment_count as usize) };
            cmd.recorder
                .lock()
                .cmd_set_color_blend_enable(first_attachment, enables);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_color_blend_equation_ext(
    cb: vk::CommandBuffer,
    first_attachment: u32,
    attachment_count: u32,
    p_equations: *const vk::ColorBlendEquationEXT,
) {
    ffi_guard((), || {
        if attachment_count == 0 || p_equations.is_null() {
            return;
        }
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let eqs: Vec<CmdSetColorBlendEquationPod> =
                unsafe { slice::from_raw_parts(p_equations, attachment_count as usize) }
                    .iter()
                    .map(|e| CmdSetColorBlendEquationPod {
                        src_color_blend_factor: e.src_color_blend_factor.as_raw(),
                        dst_color_blend_factor: e.dst_color_blend_factor.as_raw(),
                        color_blend_op: e.color_blend_op.as_raw(),
                        src_alpha_blend_factor: e.src_alpha_blend_factor.as_raw(),
                        dst_alpha_blend_factor: e.dst_alpha_blend_factor.as_raw(),
                        alpha_blend_op: e.alpha_blend_op.as_raw(),
                    })
                    .collect();
            cmd.recorder
                .lock()
                .cmd_set_color_blend_equation(first_attachment, &eqs);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_color_write_mask_ext(
    cb: vk::CommandBuffer,
    first_attachment: u32,
    attachment_count: u32,
    p_masks: *const vk::ColorComponentFlags,
) {
    ffi_guard((), || {
        if attachment_count == 0 || p_masks.is_null() {
            return;
        }
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let masks: Vec<u32> =
                unsafe { slice::from_raw_parts(p_masks, attachment_count as usize) }
                    .iter()
                    .map(|m| m.as_raw())
                    .collect();
            cmd.recorder
                .lock()
                .cmd_set_color_write_mask(first_attachment, &masks);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_color_write_enable_ext(
    cb: vk::CommandBuffer,
    attachment_count: u32,
    p_enables: *const vk::Bool32,
) {
    ffi_guard((), || {
        if attachment_count == 0 || p_enables.is_null() {
            return;
        }
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let enables = unsafe { slice::from_raw_parts(p_enables, attachment_count as usize) };
            cmd.recorder.lock().cmd_set_color_write_enable(enables);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_patch_control_points_ext(
    cb: vk::CommandBuffer,
    patch_control_points: u32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_eds2_state(3, patch_control_points);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_logic_op_ext(
    cb: vk::CommandBuffer,
    logic_op: vk::LogicOp,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_eds2_state(4, logic_op.as_raw() as u32);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_sample_mask_ext(
    cb: vk::CommandBuffer,
    samples: vk::SampleCountFlags,
    p_sample_mask: *const vk::SampleMask,
) {
    ffi_guard((), || {
        if p_sample_mask.is_null() {
            return;
        }
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let words = (samples.as_raw().max(1) as usize).div_ceil(32).max(1);
            let masks = unsafe { slice::from_raw_parts(p_sample_mask, words) };
            cmd.recorder
                .lock()
                .cmd_set_sample_mask(samples.as_raw(), masks);
        }
    });
}

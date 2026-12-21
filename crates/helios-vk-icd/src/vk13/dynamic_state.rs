//! Core + EDS1 / EDS2 / EDS3 dynamic state command buffer entrypoints.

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

pub(crate) unsafe extern "system" fn vk_cmd_bind_vertex_buffers2(
    cb: vk::CommandBuffer,
    first_binding: u32,
    binding_count: u32,
    p_buffers: *const vk::Buffer,
    p_offsets: *const vk::DeviceSize,
    p_sizes: *const vk::DeviceSize,
    p_strides: *const vk::DeviceSize,
) {
    ffi_guard((), || {
        if binding_count == 0 || p_buffers.is_null() || p_offsets.is_null() {
            return;
        }
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let n = binding_count as usize;
            let bufs = unsafe { slice::from_raw_parts(p_buffers, n) };
            let offs = unsafe { slice::from_raw_parts(p_offsets, n) };
            let sizes = if p_sizes.is_null() {
                &[]
            } else {
                unsafe { slice::from_raw_parts(p_sizes, n) }
            };
            let strides = if p_strides.is_null() {
                &[]
            } else {
                unsafe { slice::from_raw_parts(p_strides, n) }
            };
            cmd.recorder
                .lock()
                .cmd_bind_vertex_buffers2(first_binding, bufs, offs, sizes, strides);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_bind_index_buffer2_khr(
    cb: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    size: vk::DeviceSize,
    index_type: vk::IndexType,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_bind_index_buffer2(buffer, offset, size, index_type);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_trim_command_pool(
    _device: vk::Device,
    _command_pool: vk::CommandPool,
    _flags: vk::CommandPoolTrimFlags,
) {
    ffi_guard((), || {});
}

pub(crate) unsafe extern "system" fn vk_get_descriptor_set_layout_support(
    _device: vk::Device,
    _p_create_info: *const vk::DescriptorSetLayoutCreateInfo<'_>,
    p_support: *mut vk::DescriptorSetLayoutSupport<'_>,
) {
    ffi_guard((), || {
        if !p_support.is_null() {
            // SAFETY: `p_support` checked non-null above.
            unsafe {
                (*p_support).supported = vk::TRUE;
            }
        }
    });
}

pub(crate) unsafe extern "system" fn vk_get_device_buffer_memory_requirements(
    device: vk::Device,
    p_info: *const vk::DeviceBufferMemoryRequirements<'_>,
    p_memory_requirements: *mut vk::MemoryRequirements2<'_>,
) {
    ffi_guard((), || {
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        if p_info.is_null() || p_memory_requirements.is_null() {
            return;
        }
        // SAFETY: Both pointers checked non-null above.
        let info = unsafe { &*p_info };
        if info.p_create_info.is_null() {
            return;
        }
        let bci = unsafe { &*info.p_create_info };
        let reqs = if let Some((size, alignment, memory_type_bits)) = dev
            .buffer_req_table
            .lookup_local(bci.usage.as_raw(), bci.size)
        {
            vk::MemoryRequirements {
                size,
                alignment,
                memory_type_bits,
            }
        } else {
            let align = dev.buffer_req_table.max_coherent_buffer_alignment.max(256);
            vk::MemoryRequirements {
                size: bci.size.max(align).div_ceil(align) * align,
                alignment: align,
                memory_type_bits: (1u32 << dev.snapshot.memory_types.len().min(31))
                    .saturating_sub(1)
                    .max(1),
            }
        };
        unsafe {
            (*p_memory_requirements).memory_requirements = reqs;
            if let Some(ded) = find_pnext_mut::<vk::MemoryDedicatedRequirements<'_>>(
                (*p_memory_requirements).p_next,
                vk::StructureType::MEMORY_DEDICATED_REQUIREMENTS,
            ) {
                ded.prefers_dedicated_allocation = vk::FALSE;
                ded.requires_dedicated_allocation = vk::FALSE;
            }
        }
    });
}

pub(crate) unsafe extern "system" fn vk_get_device_image_memory_requirements(
    device: vk::Device,
    p_info: *const vk::DeviceImageMemoryRequirements<'_>,
    p_memory_requirements: *mut vk::MemoryRequirements2<'_>,
) {
    ffi_guard((), || {
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        if p_info.is_null() || p_memory_requirements.is_null() {
            return;
        }
        // SAFETY: Both pointers checked non-null above.
        let info = unsafe { &*p_info };
        if info.p_create_info.is_null() {
            return;
        }
        let ici = unsafe { &*info.p_create_info };
        let q = dev.transport.select_thread_queue();
        let req = unsafe { crate::build_create_image_req(HeliosHandle::NULL, ici, true) };
        let mut w = BinWriter::with_capacity(64);
        req.encode(&mut w);
        let (reqs, prefers_ded, requires_ded) = if let Ok((_, resp_bytes)) =
            dev.transport.call_sync_on_queue(
                q,
                OP_VK_GET_DEVICE_IMAGE_MEM_REQS,
                0,
                dev.context_id,
                w.as_slice(),
            ) {
            let mut r = BinReader::new(&resp_bytes);
            if let Ok(resp) = MemoryRequirementsResp::decode(&mut r) {
                (
                    vk::MemoryRequirements {
                        size: resp.size,
                        alignment: resp.alignment,
                        memory_type_bits: resp.memory_type_bits,
                    },
                    vk::FALSE,
                    vk::FALSE,
                )
            } else {
                let pixels = (ici.extent.width.max(1) as u64)
                    .saturating_mul(ici.extent.height.max(1) as u64)
                    .saturating_mul(ici.extent.depth.max(1) as u64)
                    .saturating_mul(ici.array_layers.max(1) as u64);
                let est = pixels.saturating_mul(16).div_ceil(4096) * 4096;
                let mem_bits = (1u32 << dev.snapshot.memory_types.len().min(31))
                    .saturating_sub(1)
                    .max(1);
                (
                    vk::MemoryRequirements {
                        size: est.max(4096),
                        alignment: 4096,
                        memory_type_bits: mem_bits,
                    },
                    vk::FALSE,
                    vk::FALSE,
                )
            }
        } else {
            let pixels = (ici.extent.width.max(1) as u64)
                .saturating_mul(ici.extent.height.max(1) as u64)
                .saturating_mul(ici.extent.depth.max(1) as u64)
                .saturating_mul(ici.array_layers.max(1) as u64);
            let est = pixels.saturating_mul(16).div_ceil(4096) * 4096;
            let mem_bits = (1u32 << dev.snapshot.memory_types.len().min(31))
                .saturating_sub(1)
                .max(1);
            (
                vk::MemoryRequirements {
                    size: est.max(4096),
                    alignment: 4096,
                    memory_type_bits: mem_bits,
                },
                vk::FALSE,
                vk::FALSE,
            )
        };
        unsafe {
            (*p_memory_requirements).memory_requirements = reqs;
            if let Some(ded) = find_pnext_mut::<vk::MemoryDedicatedRequirements<'_>>(
                (*p_memory_requirements).p_next,
                vk::StructureType::MEMORY_DEDICATED_REQUIREMENTS,
            ) {
                ded.prefers_dedicated_allocation = prefers_ded;
                ded.requires_dedicated_allocation = requires_ded;
            }
        }
    });
}

pub(crate) unsafe extern "system" fn vk_get_image_sparse_memory_requirements(
    _device: vk::Device,
    _image: vk::Image,
    p_sparse_memory_requirement_count: *mut u32,
    _p_sparse_memory_requirements: *mut vk::SparseImageMemoryRequirements,
) {
    ffi_guard((), || {
        if !p_sparse_memory_requirement_count.is_null() {
            // SAFETY: Non-null output count; sparseBinding is disabled on Helios.
            unsafe {
                *p_sparse_memory_requirement_count = 0;
            }
        }
    });
}

pub(crate) unsafe extern "system" fn vk_get_image_sparse_memory_requirements2(
    _device: vk::Device,
    _p_info: *const vk::ImageSparseMemoryRequirementsInfo2<'_>,
    p_sparse_memory_requirement_count: *mut u32,
    _p_sparse_memory_requirements: *mut vk::SparseImageMemoryRequirements2<'_>,
) {
    ffi_guard((), || {
        if !p_sparse_memory_requirement_count.is_null() {
            // SAFETY: Non-null output count; sparseBinding is disabled on Helios.
            unsafe {
                *p_sparse_memory_requirement_count = 0;
            }
        }
    });
}

pub(crate) unsafe extern "system" fn vk_get_device_image_sparse_memory_requirements(
    _device: vk::Device,
    _p_info: *const vk::DeviceImageMemoryRequirements<'_>,
    p_sparse_memory_requirement_count: *mut u32,
    _p_sparse_memory_requirements: *mut vk::SparseImageMemoryRequirements2<'_>,
) {
    ffi_guard((), || {
        if !p_sparse_memory_requirement_count.is_null() {
            // SAFETY: Non-null output count; sparseBinding is disabled on Helios.
            unsafe {
                *p_sparse_memory_requirement_count = 0;
            }
        }
    });
}

pub(crate) unsafe extern "system" fn vk_queue_bind_sparse(
    _queue: vk::Queue,
    bind_info_count: u32,
    _p_bind_info: *const vk::BindSparseInfo<'_>,
    _fence: vk::Fence,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_FEATURE_NOT_PRESENT, || {
        if bind_info_count == 0 {
            vk::Result::SUCCESS
        } else {
            vk::Result::ERROR_FEATURE_NOT_PRESENT
        }
    })
}

pub(crate) unsafe extern "system" fn vk_create_private_data_slot(
    device: vk::Device,
    _p_create_info: *const vk::PrivateDataSlotCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_slot: *mut vk::PrivateDataSlot,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_slot.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let slot_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::PrivateDataSlot, |q| {
                dev.transport.consumed_cmd_seq(q)
            }) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };
        // SAFETY: `p_slot` checked non-null above.
        unsafe {
            *p_slot = vk::PrivateDataSlot::from_raw(slot_h.raw());
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_destroy_private_data_slot(
    device: vk::Device,
    slot: vk::PrivateDataSlot,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        if slot == vk::PrivateDataSlot::null() {
            return;
        }
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        let slot_raw = slot.as_raw();
        dev.private_data
            .lock()
            .retain(|&(s, _, _), _| s != slot_raw);
        dev.handles.lock().free_quarantined(
            HandleType::PrivateDataSlot,
            HeliosHandle(slot_raw),
            0,
            0,
        );
    });
}

pub(crate) unsafe extern "system" fn vk_set_private_data(
    device: vk::Device,
    object_type: vk::ObjectType,
    object_handle: u64,
    slot: vk::PrivateDataSlot,
    data: u64,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        dev.private_data
            .lock()
            .insert((slot.as_raw(), object_type.as_raw(), object_handle), data);
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_get_private_data(
    device: vk::Device,
    object_type: vk::ObjectType,
    object_handle: u64,
    slot: vk::PrivateDataSlot,
    p_data: *mut u64,
) {
    ffi_guard((), || {
        if p_data.is_null() {
            return;
        }
        let val = unsafe { device_inner_from_vk(device) }
            .and_then(|dev| {
                dev.private_data
                    .lock()
                    .get(&(slot.as_raw(), object_type.as_raw(), object_handle))
                    .copied()
            })
            .unwrap_or(0);
        // SAFETY: `p_data` checked non-null above.
        unsafe {
            *p_data = val;
        }
    });
}

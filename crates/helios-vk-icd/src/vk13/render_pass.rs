//! Render passes (`vkCreateRenderPass`/`2`) and framebuffers.

use super::*;

// ---------------------------------------------------------------------------
// Render Passes & Framebuffers
// ---------------------------------------------------------------------------

pub(crate) unsafe extern "system" fn vk_create_render_pass(
    device: vk::Device,
    p_create_info: *const vk::RenderPassCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_render_pass: *mut vk::RenderPass,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_render_pass.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let rp_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::RenderPass, |q| {
                dev.transport.consumed_cmd_seq(q)
            }) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };

        let attachments = if ci.attachment_count > 0 && !ci.p_attachments.is_null() {
            unsafe { slice::from_raw_parts(ci.p_attachments, ci.attachment_count as usize) }
                .iter()
                .map(|a| AttachmentDescriptionDesc {
                    flags: a.flags.as_raw(),
                    format: a.format.as_raw(),
                    samples: a.samples.as_raw().max(1),
                    load_op: a.load_op.as_raw(),
                    store_op: a.store_op.as_raw(),
                    stencil_load_op: a.stencil_load_op.as_raw(),
                    stencil_store_op: a.stencil_store_op.as_raw(),
                    initial_layout: a.initial_layout.as_raw(),
                    final_layout: a.final_layout.as_raw(),
                })
                .collect()
        } else {
            Vec::new()
        };

        let cvt_refs =
            |ptr: *const vk::AttachmentReference, cnt: u32| -> Vec<AttachmentReferenceDesc> {
                if cnt == 0 || ptr.is_null() {
                    return Vec::new();
                }
                unsafe { slice::from_raw_parts(ptr, cnt as usize) }
                    .iter()
                    .map(|r| AttachmentReferenceDesc {
                        attachment: r.attachment,
                        layout: r.layout.as_raw(),
                        aspect_mask: 0,
                    })
                    .collect()
            };

        let subpasses = if ci.subpass_count > 0 && !ci.p_subpasses.is_null() {
            unsafe { slice::from_raw_parts(ci.p_subpasses, ci.subpass_count as usize) }
                .iter()
                .map(|s| SubpassDescriptionDesc {
                    flags: s.flags.as_raw(),
                    pipeline_bind_point: s.pipeline_bind_point.as_raw(),
                    view_mask: 0,
                    input_attachments: cvt_refs(s.p_input_attachments, s.input_attachment_count),
                    color_attachments: cvt_refs(s.p_color_attachments, s.color_attachment_count),
                    resolve_attachments: if !s.p_resolve_attachments.is_null() {
                        cvt_refs(s.p_resolve_attachments, s.color_attachment_count)
                    } else {
                        Vec::new()
                    },
                    depth_stencil_attachment: if !s.p_depth_stencil_attachment.is_null() {
                        let d = unsafe { &*s.p_depth_stencil_attachment };
                        Some(AttachmentReferenceDesc {
                            attachment: d.attachment,
                            layout: d.layout.as_raw(),
                            aspect_mask: 0,
                        })
                    } else {
                        None
                    },
                    preserve_attachments: if s.preserve_attachment_count > 0
                        && !s.p_preserve_attachments.is_null()
                    {
                        unsafe {
                            slice::from_raw_parts(
                                s.p_preserve_attachments,
                                s.preserve_attachment_count as usize,
                            )
                        }
                        .to_vec()
                    } else {
                        Vec::new()
                    },
                    depth_resolve_mode: 0,
                    stencil_resolve_mode: 0,
                    depth_stencil_resolve_attachment: None,
                    fsr_attachment: None,
                    shading_rate_attachment_texel_size: [0, 0],
                })
                .collect()
        } else {
            Vec::new()
        };

        let dependencies = if ci.dependency_count > 0 && !ci.p_dependencies.is_null() {
            unsafe { slice::from_raw_parts(ci.p_dependencies, ci.dependency_count as usize) }
                .iter()
                .map(|d| SubpassDependencyDesc {
                    src_subpass: d.src_subpass,
                    dst_subpass: d.dst_subpass,
                    src_stage_mask: d.src_stage_mask.as_raw(),
                    dst_stage_mask: d.dst_stage_mask.as_raw(),
                    src_access_mask: d.src_access_mask.as_raw(),
                    dst_access_mask: d.dst_access_mask.as_raw(),
                    dependency_flags: d.dependency_flags.as_raw(),
                    view_offset: 0,
                })
                .collect()
        } else {
            Vec::new()
        };

        let req = CreateRenderPassReq {
            render_pass_handle: rp_h,
            flags: ci.flags.as_raw(),
            attachments,
            subpasses,
            dependencies,
            correlated_view_masks: Vec::new(),
        };
        let mut w = BinWriter::with_capacity(256);
        if req.encode(&mut w).is_err() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let Ok((q, seq)) =
            dev.transport
                .send_async(OP_VK_CREATE_RENDER_PASS2, 0, dev.context_id, w.as_slice())
        else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        dev.handles.lock().stamp_origin(rp_h, q, seq);
        // SAFETY: `p_render_pass` checked non-null above.
        unsafe {
            *p_render_pass = vk::RenderPass::from_raw(rp_h.raw());
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_create_render_pass2(
    device: vk::Device,
    p_create_info: *const vk::RenderPassCreateInfo2<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_render_pass: *mut vk::RenderPass,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_render_pass.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let rp_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::RenderPass, |q| {
                dev.transport.consumed_cmd_seq(q)
            }) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };

        let attachments = if ci.attachment_count > 0 && !ci.p_attachments.is_null() {
            unsafe { slice::from_raw_parts(ci.p_attachments, ci.attachment_count as usize) }
                .iter()
                .map(|a| AttachmentDescriptionDesc {
                    flags: a.flags.as_raw(),
                    format: a.format.as_raw(),
                    samples: a.samples.as_raw().max(1),
                    load_op: a.load_op.as_raw(),
                    store_op: a.store_op.as_raw(),
                    stencil_load_op: a.stencil_load_op.as_raw(),
                    stencil_store_op: a.stencil_store_op.as_raw(),
                    initial_layout: a.initial_layout.as_raw(),
                    final_layout: a.final_layout.as_raw(),
                })
                .collect()
        } else {
            Vec::new()
        };

        let cvt_refs2 =
            |ptr: *const vk::AttachmentReference2<'_>, cnt: u32| -> Vec<AttachmentReferenceDesc> {
                if cnt == 0 || ptr.is_null() {
                    return Vec::new();
                }
                unsafe { slice::from_raw_parts(ptr, cnt as usize) }
                    .iter()
                    .map(|r| AttachmentReferenceDesc {
                        attachment: r.attachment,
                        layout: r.layout.as_raw(),
                        aspect_mask: r.aspect_mask.as_raw(),
                    })
                    .collect()
            };

        let subpasses = if ci.subpass_count > 0 && !ci.p_subpasses.is_null() {
            unsafe { slice::from_raw_parts(ci.p_subpasses, ci.subpass_count as usize) }
                .iter()
                .map(|s| {
                    let (
                        depth_resolve_mode,
                        stencil_resolve_mode,
                        depth_stencil_resolve_attachment,
                    ) = unsafe {
                        if let Some(dsr) =
                            find_pnext_const::<vk::SubpassDescriptionDepthStencilResolve<'_>>(
                                s.p_next,
                                vk::StructureType::SUBPASS_DESCRIPTION_DEPTH_STENCIL_RESOLVE,
                            )
                        {
                            let att = if !dsr.p_depth_stencil_resolve_attachment.is_null() {
                                let a = &*dsr.p_depth_stencil_resolve_attachment;
                                Some(AttachmentReferenceDesc {
                                    attachment: a.attachment,
                                    layout: a.layout.as_raw(),
                                    aspect_mask: a.aspect_mask.as_raw(),
                                })
                            } else {
                                None
                            };
                            (
                                dsr.depth_resolve_mode.as_raw(),
                                dsr.stencil_resolve_mode.as_raw(),
                                att,
                            )
                        } else {
                            (0, 0, None)
                        }
                    };
                    let (fsr_attachment, shading_rate_attachment_texel_size) = unsafe {
                        if let Some(fsr) =
                            find_pnext_const::<vk::FragmentShadingRateAttachmentInfoKHR<'_>>(
                                s.p_next,
                                vk::StructureType::FRAGMENT_SHADING_RATE_ATTACHMENT_INFO_KHR,
                            )
                        {
                            let att = if !fsr.p_fragment_shading_rate_attachment.is_null() {
                                let a = &*fsr.p_fragment_shading_rate_attachment;
                                Some(AttachmentReferenceDesc {
                                    attachment: a.attachment,
                                    layout: a.layout.as_raw(),
                                    aspect_mask: a.aspect_mask.as_raw(),
                                })
                            } else {
                                None
                            };
                            (
                                att,
                                [
                                    fsr.shading_rate_attachment_texel_size.width,
                                    fsr.shading_rate_attachment_texel_size.height,
                                ],
                            )
                        } else {
                            (None, [0, 0])
                        }
                    };
                    SubpassDescriptionDesc {
                        flags: s.flags.as_raw(),
                        pipeline_bind_point: s.pipeline_bind_point.as_raw(),
                        view_mask: s.view_mask,
                        input_attachments: cvt_refs2(
                            s.p_input_attachments,
                            s.input_attachment_count,
                        ),
                        color_attachments: cvt_refs2(
                            s.p_color_attachments,
                            s.color_attachment_count,
                        ),
                        resolve_attachments: if !s.p_resolve_attachments.is_null() {
                            cvt_refs2(s.p_resolve_attachments, s.color_attachment_count)
                        } else {
                            Vec::new()
                        },
                        depth_stencil_attachment: if !s.p_depth_stencil_attachment.is_null() {
                            let d = unsafe { &*s.p_depth_stencil_attachment };
                            Some(AttachmentReferenceDesc {
                                attachment: d.attachment,
                                layout: d.layout.as_raw(),
                                aspect_mask: d.aspect_mask.as_raw(),
                            })
                        } else {
                            None
                        },
                        preserve_attachments: if s.preserve_attachment_count > 0
                            && !s.p_preserve_attachments.is_null()
                        {
                            unsafe {
                                slice::from_raw_parts(
                                    s.p_preserve_attachments,
                                    s.preserve_attachment_count as usize,
                                )
                            }
                            .to_vec()
                        } else {
                            Vec::new()
                        },
                        depth_resolve_mode,
                        stencil_resolve_mode,
                        depth_stencil_resolve_attachment,
                        fsr_attachment,
                        shading_rate_attachment_texel_size,
                    }
                })
                .collect()
        } else {
            Vec::new()
        };

        let dependencies = if ci.dependency_count > 0 && !ci.p_dependencies.is_null() {
            unsafe { slice::from_raw_parts(ci.p_dependencies, ci.dependency_count as usize) }
                .iter()
                .map(|d| SubpassDependencyDesc {
                    src_subpass: d.src_subpass,
                    dst_subpass: d.dst_subpass,
                    src_stage_mask: d.src_stage_mask.as_raw(),
                    dst_stage_mask: d.dst_stage_mask.as_raw(),
                    src_access_mask: d.src_access_mask.as_raw(),
                    dst_access_mask: d.dst_access_mask.as_raw(),
                    dependency_flags: d.dependency_flags.as_raw(),
                    view_offset: d.view_offset,
                })
                .collect()
        } else {
            Vec::new()
        };

        let correlated_view_masks =
            if ci.correlated_view_mask_count > 0 && !ci.p_correlated_view_masks.is_null() {
                unsafe {
                    slice::from_raw_parts(
                        ci.p_correlated_view_masks,
                        ci.correlated_view_mask_count as usize,
                    )
                }
                .to_vec()
            } else {
                Vec::new()
            };

        let req = CreateRenderPassReq {
            render_pass_handle: rp_h,
            flags: ci.flags.as_raw(),
            attachments,
            subpasses,
            dependencies,
            correlated_view_masks,
        };
        let mut w = BinWriter::with_capacity(256);
        if req.encode(&mut w).is_err() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let Ok((q, seq)) =
            dev.transport
                .send_async(OP_VK_CREATE_RENDER_PASS2, 0, dev.context_id, w.as_slice())
        else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        dev.handles.lock().stamp_origin(rp_h, q, seq);
        // SAFETY: `p_render_pass` checked non-null above.
        unsafe {
            *p_render_pass = vk::RenderPass::from_raw(rp_h.raw());
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_destroy_render_pass(
    device: vk::Device,
    render_pass: vk::RenderPass,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        destroy_simple_handle(
            device,
            HandleType::RenderPass,
            OP_VK_DESTROY_RENDER_PASS,
            render_pass.as_raw(),
        );
    });
}

pub(crate) unsafe extern "system" fn vk_create_framebuffer(
    device: vk::Device,
    p_create_info: *const vk::FramebufferCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_framebuffer: *mut vk::Framebuffer,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_framebuffer.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let fb_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::Framebuffer, |q| {
                dev.transport.consumed_cmd_seq(q)
            }) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };
        let render_pass = HeliosHandle(ci.render_pass.as_raw());
        let attachments: Vec<HeliosHandle> =
            if ci.attachment_count > 0 && !ci.p_attachments.is_null() {
                unsafe { slice::from_raw_parts(ci.p_attachments, ci.attachment_count as usize) }
                    .iter()
                    .map(|v| HeliosHandle(v.as_raw()))
                    .collect()
            } else {
                Vec::new()
            };

        let q = dev.transport.select_thread_queue();
        let mut deps = Vec::with_capacity(1 + attachments.len());
        deps.push(render_pass);
        deps.extend_from_slice(&attachments);
        ensure_deps_on_queue(&dev, q, &deps);

        let req = CreateFramebufferReq {
            framebuffer_handle: fb_h,
            flags: ci.flags.as_raw(),
            render_pass,
            attachments,
            width: ci.width,
            height: ci.height,
            layers: ci.layers,
        };
        let mut w = BinWriter::with_capacity(64);
        if req.encode(&mut w).is_err() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let Ok((q_used, seq)) = dev.transport.send_async_on_queue(
            q,
            OP_VK_CREATE_FRAMEBUFFER,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        dev.handles.lock().stamp_origin(fb_h, q_used, seq);
        // SAFETY: `p_framebuffer` checked non-null above.
        unsafe {
            *p_framebuffer = vk::Framebuffer::from_raw(fb_h.raw());
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_destroy_framebuffer(
    device: vk::Device,
    framebuffer: vk::Framebuffer,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        destroy_simple_handle(
            device,
            HandleType::Framebuffer,
            OP_VK_DESTROY_FRAMEBUFFER,
            framebuffer.as_raw(),
        );
    });
}

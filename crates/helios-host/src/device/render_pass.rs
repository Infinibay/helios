//! Render passes (`vkCreateRenderPass2`) and framebuffers.

use super::*;

impl VmVkDevice {
    // -----------------------------------------------------------------------
    // Render Passes & Framebuffers
    // -----------------------------------------------------------------------

    pub(crate) fn handle_create_render_pass2(
        &mut self,
        req: CreateRenderPassReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let attachments: Vec<vk::AttachmentDescription2<'_>> = req
            .attachments
            .iter()
            .map(|a| {
                vk::AttachmentDescription2::default()
                    .flags(vk::AttachmentDescriptionFlags::from_raw(a.flags))
                    .format(vk::Format::from_raw(a.format))
                    .samples(vk::SampleCountFlags::from_raw(a.samples.max(1)))
                    .load_op(vk::AttachmentLoadOp::from_raw(a.load_op))
                    .store_op(vk::AttachmentStoreOp::from_raw(a.store_op))
                    .stencil_load_op(vk::AttachmentLoadOp::from_raw(a.stencil_load_op))
                    .stencil_store_op(vk::AttachmentStoreOp::from_raw(a.stencil_store_op))
                    .initial_layout(vk::ImageLayout::from_raw(a.initial_layout))
                    .final_layout(vk::ImageLayout::from_raw(a.final_layout))
            })
            .collect();

        let to_ref = |a: &helios_proto::vulkan::AttachmentReferenceDesc| {
            vk::AttachmentReference2::default()
                .attachment(a.attachment)
                .layout(vk::ImageLayout::from_raw(a.layout))
                .aspect_mask(vk::ImageAspectFlags::from_raw(a.aspect_mask))
        };

        let mut sp_inputs: Vec<Vec<vk::AttachmentReference2<'_>>> =
            Vec::with_capacity(req.subpasses.len());
        let mut sp_colors: Vec<Vec<vk::AttachmentReference2<'_>>> =
            Vec::with_capacity(req.subpasses.len());
        let mut sp_resolves: Vec<Vec<vk::AttachmentReference2<'_>>> =
            Vec::with_capacity(req.subpasses.len());
        let mut sp_ds: Vec<Option<vk::AttachmentReference2<'_>>> =
            Vec::with_capacity(req.subpasses.len());
        let mut sp_ds_resolve_att: Vec<Option<vk::AttachmentReference2<'_>>> =
            Vec::with_capacity(req.subpasses.len());
        let mut sp_fsr_att: Vec<Option<vk::AttachmentReference2<'_>>> =
            Vec::with_capacity(req.subpasses.len());
        for sp in &req.subpasses {
            sp_inputs.push(sp.input_attachments.iter().map(to_ref).collect());
            sp_colors.push(sp.color_attachments.iter().map(to_ref).collect());
            sp_resolves.push(sp.resolve_attachments.iter().map(to_ref).collect());
            sp_ds.push(sp.depth_stencil_attachment.as_ref().map(to_ref));
            sp_ds_resolve_att.push(sp.depth_stencil_resolve_attachment.as_ref().map(to_ref));
            sp_fsr_att.push(sp.fsr_attachment.as_ref().map(to_ref));
        }

        let mut sp_ds_resolve: Vec<Option<vk::SubpassDescriptionDepthStencilResolve<'_>>> =
            Vec::with_capacity(req.subpasses.len());
        let mut sp_fsr_info: Vec<Option<vk::FragmentShadingRateAttachmentInfoKHR<'_>>> =
            Vec::with_capacity(req.subpasses.len());
        for (i, sp) in req.subpasses.iter().enumerate() {
            if sp_ds_resolve_att[i].is_some()
                || sp.depth_resolve_mode != 0
                || sp.stencil_resolve_mode != 0
            {
                let mut dsr = vk::SubpassDescriptionDepthStencilResolve::default()
                    .depth_resolve_mode(vk::ResolveModeFlags::from_raw(sp.depth_resolve_mode))
                    .stencil_resolve_mode(vk::ResolveModeFlags::from_raw(sp.stencil_resolve_mode));
                if let Some(ref att) = sp_ds_resolve_att[i] {
                    dsr = dsr.depth_stencil_resolve_attachment(att);
                }
                sp_ds_resolve.push(Some(dsr));
            } else {
                sp_ds_resolve.push(None);
            }
            if self.active_fsr {
                if let Some(ref att) = sp_fsr_att[i] {
                    sp_fsr_info.push(Some(
                        vk::FragmentShadingRateAttachmentInfoKHR::default()
                            .fragment_shading_rate_attachment(att)
                            .shading_rate_attachment_texel_size(vk::Extent2D {
                                width: sp.shading_rate_attachment_texel_size[0].max(1),
                                height: sp.shading_rate_attachment_texel_size[1].max(1),
                            }),
                    ));
                } else {
                    sp_fsr_info.push(None);
                }
            } else {
                sp_fsr_info.push(None);
            }
        }

        let mut vk_subpasses = Vec::with_capacity(req.subpasses.len());
        for ((i, sp), (dsr_opt, fsr_opt)) in req
            .subpasses
            .iter()
            .enumerate()
            .zip(sp_ds_resolve.iter_mut().zip(sp_fsr_info.iter_mut()))
        {
            let mut s = vk::SubpassDescription2::default()
                .flags(vk::SubpassDescriptionFlags::from_raw(sp.flags))
                .pipeline_bind_point(vk::PipelineBindPoint::from_raw(sp.pipeline_bind_point))
                .view_mask(sp.view_mask)
                .input_attachments(&sp_inputs[i])
                .color_attachments(&sp_colors[i])
                .preserve_attachments(&sp.preserve_attachments);
            if !sp_resolves[i].is_empty() {
                s = s.resolve_attachments(&sp_resolves[i]);
            }
            if let Some(ref ds) = sp_ds[i] {
                s = s.depth_stencil_attachment(ds);
            }
            if let Some(dsr) = dsr_opt.as_mut() {
                s = s.push_next(dsr);
            }
            if let Some(fsr) = fsr_opt.as_mut() {
                s = s.push_next(fsr);
            }
            vk_subpasses.push(s);
        }

        let vk_deps: Vec<vk::SubpassDependency2<'_>> = req
            .dependencies
            .iter()
            .map(|d| {
                vk::SubpassDependency2::default()
                    .src_subpass(d.src_subpass)
                    .dst_subpass(d.dst_subpass)
                    .src_stage_mask(vk::PipelineStageFlags::from_raw(d.src_stage_mask))
                    .dst_stage_mask(vk::PipelineStageFlags::from_raw(d.dst_stage_mask))
                    .src_access_mask(vk::AccessFlags::from_raw(d.src_access_mask))
                    .dst_access_mask(vk::AccessFlags::from_raw(d.dst_access_mask))
                    .dependency_flags(vk::DependencyFlags::from_raw(d.dependency_flags))
                    .view_offset(d.view_offset)
            })
            .collect();

        let rp_ci = vk::RenderPassCreateInfo2::default()
            .flags(vk::RenderPassCreateFlags::from_raw(req.flags))
            .attachments(&attachments)
            .subpasses(&vk_subpasses)
            .dependencies(&vk_deps)
            .correlated_view_masks(&req.correlated_view_masks);

        // SAFETY: All attachment/subpass/dependency vectors live across `create_render_pass2`.
        match unsafe { self.device.create_render_pass2(&rp_ci, None) } {
            Ok(vk_rp) => {
                if let Err(e) = self.render_passes.insert(req.render_pass_handle, vk_rp) {
                    // SAFETY: Clean up render pass on slab insert failure.
                    unsafe {
                        self.device.destroy_render_pass(vk_rp, None);
                    }
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_RENDER_PASS2,
                        req.render_pass_handle,
                        e.vk_result(),
                        HeliosErrorCode::InvalidHandle,
                        format!("CreateRenderPass2 slab insert failed: {e:?}"),
                        status_block,
                    );
                }
                self.ok_if_sync(wants_reply)
            }
            Err(e) => {
                let _ = self
                    .render_passes
                    .insert_poisoned(req.render_pass_handle, e.as_raw());
                self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_CREATE_RENDER_PASS2,
                    req.render_pass_handle,
                    e.as_raw(),
                    HeliosErrorCode::InternalError,
                    format!("vkCreateRenderPass2 failed: {e:?}"),
                    status_block,
                )
            }
        }
    }

    pub(crate) fn handle_create_framebuffer(
        &mut self,
        req: CreateFramebufferReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let Ok(&rp) = self.render_passes.get(req.render_pass) else {
            let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
            let _ = self
                .framebuffers
                .insert_poisoned(req.framebuffer_handle, err);
            return self.fail_or_poison(
                wants_reply,
                seq_id,
                queue_id,
                op::OP_VK_CREATE_FRAMEBUFFER,
                req.framebuffer_handle,
                err,
                HeliosErrorCode::InvalidHandle,
                "unknown render pass for CreateFramebuffer",
                status_block,
            );
        };
        let mut views = Vec::with_capacity(req.attachments.len());
        for &ah in &req.attachments {
            match self.image_views.get(ah) {
                Ok(&v) => views.push(v),
                Err(e) => {
                    let _ = self
                        .framebuffers
                        .insert_poisoned(req.framebuffer_handle, e.vk_result());
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_FRAMEBUFFER,
                        req.framebuffer_handle,
                        e.vk_result(),
                        HeliosErrorCode::InvalidHandle,
                        format!("unknown image view in CreateFramebuffer: {e:?}"),
                        status_block,
                    );
                }
            }
        }
        let fb_ci = vk::FramebufferCreateInfo::default()
            .flags(vk::FramebufferCreateFlags::from_raw(req.flags))
            .render_pass(rp)
            .attachments(&views)
            .width(req.width.max(1))
            .height(req.height.max(1))
            .layers(req.layers.max(1));
        // SAFETY: `rp` and `views` belong to `self.device`.
        match unsafe { self.device.create_framebuffer(&fb_ci, None) } {
            Ok(vk_fb) => {
                if let Err(e) = self.framebuffers.insert(req.framebuffer_handle, vk_fb) {
                    // SAFETY: Clean up framebuffer on slab insert error.
                    unsafe {
                        self.device.destroy_framebuffer(vk_fb, None);
                    }
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_FRAMEBUFFER,
                        req.framebuffer_handle,
                        e.vk_result(),
                        HeliosErrorCode::InvalidHandle,
                        format!("CreateFramebuffer slab insert failed: {e:?}"),
                        status_block,
                    );
                }
                self.ok_if_sync(wants_reply)
            }
            Err(e) => {
                let _ = self
                    .framebuffers
                    .insert_poisoned(req.framebuffer_handle, e.as_raw());
                self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_CREATE_FRAMEBUFFER,
                    req.framebuffer_handle,
                    e.as_raw(),
                    HeliosErrorCode::InternalError,
                    format!("vkCreateFramebuffer failed: {e:?}"),
                    status_block,
                )
            }
        }
    }
}

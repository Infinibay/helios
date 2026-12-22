//! HCMD pipeline barriers, events, dynamic rendering, render passes, and attachment clear replay (`0x0020..=0x0029`).

use super::*;
use helios_proto::cmd_stream::{CmdRecordHeader, CmdRecordReader};

impl VmVkDevice {
    pub(super) fn replay_sync_and_render(
        &mut self,
        cmd_buf: vk::CommandBuffer,
        rec_hdr: CmdRecordHeader,
        mut rec: CmdRecordReader<'_>,
    ) -> Result<(), String> {
        match rec_hdr.opcode {
            // -----------------------------------------------------------
            // 0x0020..=0x0029: Sync, Dynamic Rendering & Render Passes
            // -----------------------------------------------------------
            cmd_op::PIPELINE_BARRIER2 => {
                let mems: &[CmdMemoryBarrier2Pod] =
                    rec.read_pod_slice(4096).map_err(|e| e.to_string())?;
                let bufs: &[CmdBufferBarrier2Pod] =
                    rec.read_pod_slice(16_384).map_err(|e| e.to_string())?;
                let imgs: &[CmdImageBarrier2Pod] =
                    rec.read_pod_slice(16_384).map_err(|e| e.to_string())?;
                self.scratch.mem_barriers.clear();
                for m in mems {
                    self.scratch.mem_barriers.push(
                        vk::MemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::from_raw(m.src_stage_mask))
                            .src_access_mask(vk::AccessFlags2::from_raw(m.src_access_mask))
                            .dst_stage_mask(vk::PipelineStageFlags2::from_raw(m.dst_stage_mask))
                            .dst_access_mask(vk::AccessFlags2::from_raw(m.dst_access_mask)),
                    );
                }
                self.scratch.buf_barriers.clear();
                for b in bufs {
                    if let Some(vb) = self.buffers.get(b.buffer).ok().and_then(|x| x.vk_buffer) {
                        self.scratch.buf_barriers.push(
                            vk::BufferMemoryBarrier2::default()
                                .src_stage_mask(vk::PipelineStageFlags2::from_raw(b.src_stage_mask))
                                .src_access_mask(vk::AccessFlags2::from_raw(b.src_access_mask))
                                .dst_stage_mask(vk::PipelineStageFlags2::from_raw(b.dst_stage_mask))
                                .dst_access_mask(vk::AccessFlags2::from_raw(b.dst_access_mask))
                                .src_queue_family_index(b.src_queue_family)
                                .dst_queue_family_index(b.dst_queue_family)
                                .buffer(vb)
                                .offset(b.offset)
                                .size(b.size),
                        );
                    }
                }
                self.scratch.img_barriers.clear();
                for im in imgs {
                    if let Ok(ie) = self.images.get(im.image) {
                        self.scratch.img_barriers.push(
                            vk::ImageMemoryBarrier2::default()
                                .src_stage_mask(vk::PipelineStageFlags2::from_raw(
                                    im.src_stage_mask,
                                ))
                                .src_access_mask(vk::AccessFlags2::from_raw(im.src_access_mask))
                                .dst_stage_mask(vk::PipelineStageFlags2::from_raw(
                                    im.dst_stage_mask,
                                ))
                                .dst_access_mask(vk::AccessFlags2::from_raw(im.dst_access_mask))
                                .old_layout(vk::ImageLayout::from_raw(im.old_layout))
                                .new_layout(vk::ImageLayout::from_raw(im.new_layout))
                                .src_queue_family_index(im.src_queue_family)
                                .dst_queue_family_index(im.dst_queue_family)
                                .image(ie.vk_image)
                                .subresource_range(vk::ImageSubresourceRange {
                                    aspect_mask: vk::ImageAspectFlags::from_raw(im.aspect_mask),
                                    base_mip_level: im.base_mip_level,
                                    level_count: im.level_count,
                                    base_array_layer: im.base_array_layer,
                                    layer_count: im.layer_count,
                                }),
                        );
                    }
                }
                let dependency_flags = vk::DependencyFlags::from_raw(rec_hdr.flags as u32);
                if self.supports_sync2 {
                    let dep = vk::DependencyInfo::default()
                        .dependency_flags(dependency_flags)
                        .memory_barriers(&self.scratch.mem_barriers)
                        .buffer_memory_barriers(&self.scratch.buf_barriers)
                        .image_memory_barriers(&self.scratch.img_barriers);
                    // SAFETY: All handles belong to `self.device`.
                    unsafe {
                        self.device.cmd_pipeline_barrier2(cmd_buf, &dep);
                    }
                } else {
                    let mut src_stage = vk::PipelineStageFlags::empty();
                    let mut dst_stage = vk::PipelineStageFlags::empty();
                    let mut mb1 = Vec::with_capacity(mems.len());
                    for m in mems {
                        src_stage |= stage2_to_stage1(m.src_stage_mask);
                        dst_stage |= stage2_to_stage1(m.dst_stage_mask);
                        mb1.push(
                            vk::MemoryBarrier::default()
                                .src_access_mask(access2_to_access1(m.src_access_mask))
                                .dst_access_mask(access2_to_access1(m.dst_access_mask)),
                        );
                    }
                    let mut bb1 = Vec::with_capacity(self.scratch.buf_barriers.len());
                    for b in &self.scratch.buf_barriers {
                        src_stage |= stage2_to_stage1(b.src_stage_mask.as_raw());
                        dst_stage |= stage2_to_stage1(b.dst_stage_mask.as_raw());
                        bb1.push(
                            vk::BufferMemoryBarrier::default()
                                .src_access_mask(access2_to_access1(b.src_access_mask.as_raw()))
                                .dst_access_mask(access2_to_access1(b.dst_access_mask.as_raw()))
                                .src_queue_family_index(b.src_queue_family_index)
                                .dst_queue_family_index(b.dst_queue_family_index)
                                .buffer(b.buffer)
                                .offset(b.offset)
                                .size(b.size),
                        );
                    }
                    let mut ib1 = Vec::with_capacity(self.scratch.img_barriers.len());
                    for im in &self.scratch.img_barriers {
                        src_stage |= stage2_to_stage1(im.src_stage_mask.as_raw());
                        dst_stage |= stage2_to_stage1(im.dst_stage_mask.as_raw());
                        ib1.push(
                            vk::ImageMemoryBarrier::default()
                                .src_access_mask(access2_to_access1(im.src_access_mask.as_raw()))
                                .dst_access_mask(access2_to_access1(im.dst_access_mask.as_raw()))
                                .old_layout(im.old_layout)
                                .new_layout(im.new_layout)
                                .src_queue_family_index(im.src_queue_family_index)
                                .dst_queue_family_index(im.dst_queue_family_index)
                                .image(im.image)
                                .subresource_range(im.subresource_range),
                        );
                    }
                    if src_stage.is_empty() {
                        src_stage = vk::PipelineStageFlags::ALL_COMMANDS;
                    }
                    if dst_stage.is_empty() {
                        dst_stage = vk::PipelineStageFlags::ALL_COMMANDS;
                    }
                    // SAFETY: All handles belong to `self.device`.
                    unsafe {
                        self.device.cmd_pipeline_barrier(
                            cmd_buf,
                            src_stage,
                            dst_stage,
                            dependency_flags,
                            &mb1,
                            &bb1,
                            &ib1,
                        );
                    }
                }
            }
            cmd_op::SET_EVENT2 => {
                let h: &CmdSetEvent2Header = rec.read_pod().map_err(|e| e.to_string())?;
                let mems: &[CmdMemoryBarrier2Pod] =
                    rec.read_pod_slice(4096).map_err(|e| e.to_string())?;
                let bufs: &[CmdBufferBarrier2Pod] =
                    rec.read_pod_slice(16_384).map_err(|e| e.to_string())?;
                let imgs: &[CmdImageBarrier2Pod] =
                    rec.read_pod_slice(16_384).map_err(|e| e.to_string())?;
                if let Ok(&ev) = self.events.get(h.event) {
                    self.scratch.mem_barriers.clear();
                    for m in mems {
                        self.scratch.mem_barriers.push(
                            vk::MemoryBarrier2::default()
                                .src_stage_mask(vk::PipelineStageFlags2::from_raw(m.src_stage_mask))
                                .src_access_mask(vk::AccessFlags2::from_raw(m.src_access_mask))
                                .dst_stage_mask(vk::PipelineStageFlags2::from_raw(m.dst_stage_mask))
                                .dst_access_mask(vk::AccessFlags2::from_raw(m.dst_access_mask)),
                        );
                    }
                    self.scratch.buf_barriers.clear();
                    for b in bufs {
                        if let Some(vb) = self.buffers.get(b.buffer).ok().and_then(|x| x.vk_buffer)
                        {
                            self.scratch.buf_barriers.push(
                                vk::BufferMemoryBarrier2::default()
                                    .src_stage_mask(vk::PipelineStageFlags2::from_raw(
                                        b.src_stage_mask,
                                    ))
                                    .src_access_mask(vk::AccessFlags2::from_raw(b.src_access_mask))
                                    .dst_stage_mask(vk::PipelineStageFlags2::from_raw(
                                        b.dst_stage_mask,
                                    ))
                                    .dst_access_mask(vk::AccessFlags2::from_raw(b.dst_access_mask))
                                    .src_queue_family_index(b.src_queue_family)
                                    .dst_queue_family_index(b.dst_queue_family)
                                    .buffer(vb)
                                    .offset(b.offset)
                                    .size(b.size),
                            );
                        }
                    }
                    self.scratch.img_barriers.clear();
                    for im in imgs {
                        if let Ok(ie) = self.images.get(im.image) {
                            self.scratch.img_barriers.push(
                                vk::ImageMemoryBarrier2::default()
                                    .src_stage_mask(vk::PipelineStageFlags2::from_raw(
                                        im.src_stage_mask,
                                    ))
                                    .src_access_mask(vk::AccessFlags2::from_raw(im.src_access_mask))
                                    .dst_stage_mask(vk::PipelineStageFlags2::from_raw(
                                        im.dst_stage_mask,
                                    ))
                                    .dst_access_mask(vk::AccessFlags2::from_raw(im.dst_access_mask))
                                    .old_layout(vk::ImageLayout::from_raw(im.old_layout))
                                    .new_layout(vk::ImageLayout::from_raw(im.new_layout))
                                    .src_queue_family_index(im.src_queue_family)
                                    .dst_queue_family_index(im.dst_queue_family)
                                    .image(ie.vk_image)
                                    .subresource_range(vk::ImageSubresourceRange {
                                        aspect_mask: vk::ImageAspectFlags::from_raw(im.aspect_mask),
                                        base_mip_level: im.base_mip_level,
                                        level_count: im.level_count,
                                        base_array_layer: im.base_array_layer,
                                        layer_count: im.layer_count,
                                    }),
                            );
                        }
                    }
                    if self.supports_sync2 {
                        let dep = vk::DependencyInfo::default()
                            .memory_barriers(&self.scratch.mem_barriers)
                            .buffer_memory_barriers(&self.scratch.buf_barriers)
                            .image_memory_barriers(&self.scratch.img_barriers);
                        // SAFETY: `ev` and all barrier handles belong to `self.device`.
                        unsafe {
                            self.device.cmd_set_event2(cmd_buf, ev, &dep);
                        }
                    } else {
                        let mut stage = vk::PipelineStageFlags::empty();
                        for m in mems {
                            stage |= stage2_to_stage1(m.src_stage_mask);
                        }
                        for b in &self.scratch.buf_barriers {
                            stage |= stage2_to_stage1(b.src_stage_mask.as_raw());
                        }
                        for im in &self.scratch.img_barriers {
                            stage |= stage2_to_stage1(im.src_stage_mask.as_raw());
                        }
                        if stage.is_empty() {
                            stage = vk::PipelineStageFlags::ALL_COMMANDS;
                        }
                        // SAFETY: `ev` belongs to `self.device`.
                        unsafe {
                            self.device.cmd_set_event(cmd_buf, ev, stage);
                        }
                    }
                }
            }
            cmd_op::RESET_EVENT2 => {
                let a: &CmdResetEvent2Args = rec.read_pod().map_err(|e| e.to_string())?;
                if let Ok(&ev) = self.events.get(a.event) {
                    if self.supports_sync2 {
                        // SAFETY: `ev` belongs to `self.device`.
                        unsafe {
                            self.device.cmd_reset_event2(
                                cmd_buf,
                                ev,
                                vk::PipelineStageFlags2::from_raw(a.stage_mask),
                            );
                        }
                    } else {
                        // SAFETY: `ev` belongs to `self.device`.
                        unsafe {
                            self.device.cmd_reset_event(
                                cmd_buf,
                                ev,
                                stage2_to_stage1(a.stage_mask),
                            );
                        }
                    }
                }
            }
            cmd_op::WAIT_EVENTS2 => {
                let h: &CmdWaitEvents2Header = rec.read_pod().map_err(|e| e.to_string())?;
                let ev_handles: &[HeliosHandle] =
                    rec.read_pod_slice(64).map_err(|e| e.to_string())?;
                let dep_count = (h.dep_count as usize).min(64);
                let mut dep_mems: Vec<Vec<vk::MemoryBarrier2<'static>>> =
                    Vec::with_capacity(dep_count);
                let mut dep_bufs: Vec<Vec<vk::BufferMemoryBarrier2<'static>>> =
                    Vec::with_capacity(dep_count);
                let mut dep_imgs: Vec<Vec<vk::ImageMemoryBarrier2<'static>>> =
                    Vec::with_capacity(dep_count);
                for _ in 0..dep_count {
                    let mems: &[CmdMemoryBarrier2Pod] =
                        rec.read_pod_slice(4096).map_err(|e| e.to_string())?;
                    let bufs: &[CmdBufferBarrier2Pod] =
                        rec.read_pod_slice(16_384).map_err(|e| e.to_string())?;
                    let imgs: &[CmdImageBarrier2Pod] =
                        rec.read_pod_slice(16_384).map_err(|e| e.to_string())?;
                    dep_mems.push(
                        mems.iter()
                            .map(|m| {
                                vk::MemoryBarrier2::default()
                                    .src_stage_mask(vk::PipelineStageFlags2::from_raw(
                                        m.src_stage_mask,
                                    ))
                                    .src_access_mask(vk::AccessFlags2::from_raw(m.src_access_mask))
                                    .dst_stage_mask(vk::PipelineStageFlags2::from_raw(
                                        m.dst_stage_mask,
                                    ))
                                    .dst_access_mask(vk::AccessFlags2::from_raw(m.dst_access_mask))
                            })
                            .collect(),
                    );
                    let mut vb_list = Vec::with_capacity(bufs.len());
                    for b in bufs {
                        if let Some(vb) = self.buffers.get(b.buffer).ok().and_then(|x| x.vk_buffer)
                        {
                            vb_list.push(
                                vk::BufferMemoryBarrier2::default()
                                    .src_stage_mask(vk::PipelineStageFlags2::from_raw(
                                        b.src_stage_mask,
                                    ))
                                    .src_access_mask(vk::AccessFlags2::from_raw(b.src_access_mask))
                                    .dst_stage_mask(vk::PipelineStageFlags2::from_raw(
                                        b.dst_stage_mask,
                                    ))
                                    .dst_access_mask(vk::AccessFlags2::from_raw(b.dst_access_mask))
                                    .src_queue_family_index(b.src_queue_family)
                                    .dst_queue_family_index(b.dst_queue_family)
                                    .buffer(vb)
                                    .offset(b.offset)
                                    .size(b.size),
                            );
                        }
                    }
                    dep_bufs.push(vb_list);
                    let mut vi_list = Vec::with_capacity(imgs.len());
                    for im in imgs {
                        if let Ok(ie) = self.images.get(im.image) {
                            vi_list.push(
                                vk::ImageMemoryBarrier2::default()
                                    .src_stage_mask(vk::PipelineStageFlags2::from_raw(
                                        im.src_stage_mask,
                                    ))
                                    .src_access_mask(vk::AccessFlags2::from_raw(im.src_access_mask))
                                    .dst_stage_mask(vk::PipelineStageFlags2::from_raw(
                                        im.dst_stage_mask,
                                    ))
                                    .dst_access_mask(vk::AccessFlags2::from_raw(im.dst_access_mask))
                                    .old_layout(vk::ImageLayout::from_raw(im.old_layout))
                                    .new_layout(vk::ImageLayout::from_raw(im.new_layout))
                                    .src_queue_family_index(im.src_queue_family)
                                    .dst_queue_family_index(im.dst_queue_family)
                                    .image(ie.vk_image)
                                    .subresource_range(vk::ImageSubresourceRange {
                                        aspect_mask: vk::ImageAspectFlags::from_raw(im.aspect_mask),
                                        base_mip_level: im.base_mip_level,
                                        level_count: im.level_count,
                                        base_array_layer: im.base_array_layer,
                                        layer_count: im.layer_count,
                                    }),
                            );
                        }
                    }
                    dep_imgs.push(vi_list);
                }
                let mut vk_events = Vec::with_capacity(ev_handles.len());
                let mut all_valid = !ev_handles.is_empty();
                for &eh in ev_handles {
                    if let Ok(&ev) = self.events.get(eh) {
                        vk_events.push(ev);
                    } else {
                        all_valid = false;
                        break;
                    }
                }
                if all_valid {
                    if self.supports_sync2 && dep_count == vk_events.len() {
                        let deps: Vec<vk::DependencyInfo<'_>> = (0..dep_count)
                            .map(|i| {
                                vk::DependencyInfo::default()
                                    .memory_barriers(&dep_mems[i])
                                    .buffer_memory_barriers(&dep_bufs[i])
                                    .image_memory_barriers(&dep_imgs[i])
                            })
                            .collect();
                        // SAFETY: All event and barrier handles belong to `self.device`.
                        unsafe {
                            self.device.cmd_wait_events2(cmd_buf, &vk_events, &deps);
                        }
                    } else {
                        let mut src_stage = vk::PipelineStageFlags::empty();
                        let mut dst_stage = vk::PipelineStageFlags::empty();
                        let mut mb1 = Vec::new();
                        let mut bb1 = Vec::new();
                        let mut ib1 = Vec::new();
                        for i in 0..dep_count {
                            for m in &dep_mems[i] {
                                src_stage |= stage2_to_stage1(m.src_stage_mask.as_raw());
                                dst_stage |= stage2_to_stage1(m.dst_stage_mask.as_raw());
                                mb1.push(
                                    vk::MemoryBarrier::default()
                                        .src_access_mask(access2_to_access1(
                                            m.src_access_mask.as_raw(),
                                        ))
                                        .dst_access_mask(access2_to_access1(
                                            m.dst_access_mask.as_raw(),
                                        )),
                                );
                            }
                            for b in &dep_bufs[i] {
                                src_stage |= stage2_to_stage1(b.src_stage_mask.as_raw());
                                dst_stage |= stage2_to_stage1(b.dst_stage_mask.as_raw());
                                bb1.push(
                                    vk::BufferMemoryBarrier::default()
                                        .src_access_mask(access2_to_access1(
                                            b.src_access_mask.as_raw(),
                                        ))
                                        .dst_access_mask(access2_to_access1(
                                            b.dst_access_mask.as_raw(),
                                        ))
                                        .src_queue_family_index(b.src_queue_family_index)
                                        .dst_queue_family_index(b.dst_queue_family_index)
                                        .buffer(b.buffer)
                                        .offset(b.offset)
                                        .size(b.size),
                                );
                            }
                            for im in &dep_imgs[i] {
                                src_stage |= stage2_to_stage1(im.src_stage_mask.as_raw());
                                dst_stage |= stage2_to_stage1(im.dst_stage_mask.as_raw());
                                ib1.push(
                                    vk::ImageMemoryBarrier::default()
                                        .src_access_mask(access2_to_access1(
                                            im.src_access_mask.as_raw(),
                                        ))
                                        .dst_access_mask(access2_to_access1(
                                            im.dst_access_mask.as_raw(),
                                        ))
                                        .old_layout(im.old_layout)
                                        .new_layout(im.new_layout)
                                        .src_queue_family_index(im.src_queue_family_index)
                                        .dst_queue_family_index(im.dst_queue_family_index)
                                        .image(im.image)
                                        .subresource_range(im.subresource_range),
                                );
                            }
                        }
                        if src_stage.is_empty() {
                            src_stage = vk::PipelineStageFlags::ALL_COMMANDS;
                        }
                        if dst_stage.is_empty() {
                            dst_stage = vk::PipelineStageFlags::ALL_COMMANDS;
                        }
                        // SAFETY: All event and barrier handles belong to `self.device`.
                        unsafe {
                            self.device.cmd_wait_events(
                                cmd_buf, &vk_events, src_stage, dst_stage, &mb1, &bb1, &ib1,
                            );
                        }
                    }
                }
            }
            cmd_op::BEGIN_RENDERING => {
                let h: &CmdBeginRenderingHeader = rec.read_pod().map_err(|e| e.to_string())?;
                let color_pods: &[CmdRenderingAttachmentPod] =
                    rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                let depth_pod = if h.has_depth != 0 {
                    Some(
                        *rec.read_pod::<CmdRenderingAttachmentPod>()
                            .map_err(|e| e.to_string())?,
                    )
                } else {
                    None
                };
                let stencil_pod = if h.has_stencil != 0 {
                    Some(
                        *rec.read_pod::<CmdRenderingAttachmentPod>()
                            .map_err(|e| e.to_string())?,
                    )
                } else {
                    None
                };
                let fsr_pod = if h.has_fsr != 0 {
                    Some(
                        *rec.read_pod::<CmdRenderingFsrPod>()
                            .map_err(|e| e.to_string())?,
                    )
                } else {
                    None
                };
                if self.supports_dynamic_rendering {
                    let image_views = &self.image_views;
                    let to_att = |p: &CmdRenderingAttachmentPod| {
                        let view = if p.image_view.is_null() {
                            vk::ImageView::null()
                        } else {
                            image_views
                                .get(p.image_view)
                                .copied()
                                .unwrap_or(vk::ImageView::null())
                        };
                        let resolve_view = if p.resolve_image_view.is_null() {
                            vk::ImageView::null()
                        } else {
                            image_views
                                .get(p.resolve_image_view)
                                .copied()
                                .unwrap_or(vk::ImageView::null())
                        };
                        vk::RenderingAttachmentInfo::default()
                            .image_view(view)
                            .image_layout(vk::ImageLayout::from_raw(p.image_layout))
                            .resolve_mode(vk::ResolveModeFlags::from_raw(p.resolve_mode))
                            .resolve_image_view(resolve_view)
                            .resolve_image_layout(vk::ImageLayout::from_raw(p.resolve_image_layout))
                            .load_op(vk::AttachmentLoadOp::from_raw(p.load_op))
                            .store_op(vk::AttachmentStoreOp::from_raw(p.store_op))
                            .clear_value(to_vk_clear_value(p.clear_value))
                    };
                    self.scratch.rendering_colors.clear();
                    self.scratch.rendering_colors.reserve(color_pods.len());
                    for p in color_pods {
                        self.scratch.rendering_colors.push(to_att(p));
                    }
                    let depth_att = depth_pod.as_ref().map(to_att);
                    let stencil_att = stencil_pod.as_ref().map(to_att);
                    // Strip `CONTENTS_SECONDARY_COMMAND_BUFFERS` since secondary CBs are spliced inline on guest.
                    let rendering_flags = vk::RenderingFlags::from_raw(h.flags)
                        & !vk::RenderingFlags::CONTENTS_SECONDARY_COMMAND_BUFFERS;
                    let mut ri = vk::RenderingInfo::default()
                        .flags(rendering_flags)
                        .render_area(vk::Rect2D {
                            offset: vk::Offset2D {
                                x: h.render_area.x,
                                y: h.render_area.y,
                            },
                            extent: vk::Extent2D {
                                width: h.render_area.width,
                                height: h.render_area.height,
                            },
                        })
                        .layer_count(h.layer_count.max(1))
                        .view_mask(h.view_mask)
                        .color_attachments(&self.scratch.rendering_colors);
                    if let Some(ref da) = depth_att {
                        ri = ri.depth_attachment(da);
                    }
                    if let Some(ref sa) = stencil_att {
                        ri = ri.stencil_attachment(sa);
                    }
                    let mut fsr_att_info = fsr_pod.map(|fp| {
                        let view = if fp.image_view.is_null() {
                            vk::ImageView::null()
                        } else {
                            self.image_views
                                .get(fp.image_view)
                                .copied()
                                .unwrap_or(vk::ImageView::null())
                        };
                        vk::RenderingFragmentShadingRateAttachmentInfoKHR::default()
                            .image_view(view)
                            .image_layout(vk::ImageLayout::from_raw(fp.image_layout))
                            .shading_rate_attachment_texel_size(vk::Extent2D {
                                width: fp.texel_width.max(1),
                                height: fp.texel_height.max(1),
                            })
                    });
                    if self.active_fsr {
                        if let Some(ref mut fsr_info) = fsr_att_info {
                            ri = ri.push_next(fsr_info);
                        }
                    }
                    // SAFETY: All attachment views belong to `self.device` and `dynamic_rendering` is active.
                    unsafe {
                        self.device.cmd_begin_rendering(cmd_buf, &ri);
                    }
                }
            }
            cmd_op::END_RENDERING => {
                if self.supports_dynamic_rendering {
                    // SAFETY: `cmd_buf` is inside dynamic rendering.
                    unsafe {
                        self.device.cmd_end_rendering(cmd_buf);
                    }
                }
            }
            cmd_op::BEGIN_RENDER_PASS2 => {
                let h: &CmdBeginRenderPassHeader = rec.read_pod().map_err(|e| e.to_string())?;
                let clears_pod: &[CmdClearValuePod] =
                    rec.read_pod_slice(64).map_err(|e| e.to_string())?;
                if let (Ok(&rp), Ok(&fb)) = (
                    self.render_passes.get(h.render_pass),
                    self.framebuffers.get(h.framebuffer),
                ) {
                    self.scratch.clear_values.clear();
                    self.scratch.clear_values.reserve(clears_pod.len());
                    for &c in clears_pod {
                        self.scratch.clear_values.push(to_vk_clear_value(c));
                    }
                    let rp_bi = vk::RenderPassBeginInfo::default()
                        .render_pass(rp)
                        .framebuffer(fb)
                        .render_area(vk::Rect2D {
                            offset: vk::Offset2D {
                                x: h.render_area.x,
                                y: h.render_area.y,
                            },
                            extent: vk::Extent2D {
                                width: h.render_area.width,
                                height: h.render_area.height,
                            },
                        })
                        .clear_values(&self.scratch.clear_values);
                    // Always use `INLINE` because secondary command buffers are spliced inline on guest.
                    if self.caps.api_version >= vk::API_VERSION_1_2 {
                        let sub_bi =
                            vk::SubpassBeginInfo::default().contents(vk::SubpassContents::INLINE);
                        // SAFETY: `rp` and `fb` belong to `self.device`.
                        unsafe {
                            self.device.cmd_begin_render_pass2(cmd_buf, &rp_bi, &sub_bi);
                        }
                    } else {
                        // SAFETY: `rp` and `fb` belong to `self.device`.
                        unsafe {
                            self.device.cmd_begin_render_pass(
                                cmd_buf,
                                &rp_bi,
                                vk::SubpassContents::INLINE,
                            );
                        }
                    }
                }
            }
            cmd_op::NEXT_SUBPASS2 => {
                let _a: &CmdNextSubpassArgs = rec.read_pod().map_err(|e| e.to_string())?;
                // Always use `INLINE` because secondary command buffers are spliced inline on guest.
                if self.caps.api_version >= vk::API_VERSION_1_2 {
                    let sub_bi =
                        vk::SubpassBeginInfo::default().contents(vk::SubpassContents::INLINE);
                    let sub_ei = vk::SubpassEndInfo::default();
                    // SAFETY: `cmd_buf` is inside a render pass.
                    unsafe {
                        self.device.cmd_next_subpass2(cmd_buf, &sub_bi, &sub_ei);
                    }
                } else {
                    // SAFETY: `cmd_buf` is inside a render pass.
                    unsafe {
                        self.device
                            .cmd_next_subpass(cmd_buf, vk::SubpassContents::INLINE);
                    }
                }
            }
            cmd_op::END_RENDER_PASS2 => {
                let sub_ei = vk::SubpassEndInfo::default();
                // SAFETY: `cmd_buf` is inside a render pass.
                unsafe {
                    self.device.cmd_end_render_pass2(cmd_buf, &sub_ei);
                }
            }
            cmd_op::CLEAR_ATTACHMENTS => {
                let _h: &CmdClearAttachmentsHeader = rec.read_pod().map_err(|e| e.to_string())?;
                let atts_pod: &[CmdClearAttachmentPod] =
                    rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                let rects_pod: &[CmdClearRectPod] =
                    rec.read_pod_slice(64).map_err(|e| e.to_string())?;
                self.scratch.clear_attachments.clear();
                self.scratch.clear_attachments.reserve(atts_pod.len());
                for a in atts_pod {
                    self.scratch.clear_attachments.push(vk::ClearAttachment {
                        aspect_mask: vk::ImageAspectFlags::from_raw(a.aspect_mask),
                        color_attachment: a.color_attachment,
                        clear_value: to_vk_clear_value(a.clear_value),
                    });
                }
                self.scratch.clear_rects.clear();
                self.scratch.clear_rects.reserve(rects_pod.len());
                for r in rects_pod {
                    self.scratch.clear_rects.push(vk::ClearRect {
                        rect: vk::Rect2D {
                            offset: vk::Offset2D {
                                x: r.rect.x,
                                y: r.rect.y,
                            },
                            extent: vk::Extent2D {
                                width: r.rect.width,
                                height: r.rect.height,
                            },
                        },
                        base_array_layer: r.base_array_layer,
                        layer_count: r.layer_count,
                    });
                }
                if !self.scratch.clear_attachments.is_empty()
                    && !self.scratch.clear_rects.is_empty()
                {
                    // SAFETY: `cmd_buf` is inside a render pass.
                    unsafe {
                        self.device.cmd_clear_attachments(
                            cmd_buf,
                            &self.scratch.clear_attachments,
                            &self.scratch.clear_rects,
                        );
                    }
                }
            }

            _ => {
                // Forward-compatible ignore of unimplemented optional records.
            }
        }
        Ok(())
    }
}

//! WSI frame presentation, synchronous `ReadbackShm` copy/readback, and direct HPRS present submit.

use super::*;

impl VmVkDevice {
    pub(super) fn handle_wsi_present(
        &mut self,
        req: WsiPresentReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let (
            surface_id,
            width,
            height,
            vk_format,
            vk_image,
            timeline_sync_slot,
            present_id_sync_slot,
            render_done_val,
            encode_done_val,
            timeline_sem,
            active_mode,
        ) = {
            let Ok(sc) = self.swapchains.get_mut(req.swapchain_handle) else {
                return DispatchOutcome::err_reply(
                    vk::Result::ERROR_OUT_OF_DATE_KHR.as_raw(),
                    HeliosErrorCode::InvalidHandle,
                    "unknown swapchain handle",
                );
            };
            let Some(img) = sc.images.get_mut(req.image_index as usize) else {
                return DispatchOutcome::err_reply(
                    vk::Result::ERROR_OUT_OF_DATE_KHR.as_raw(),
                    HeliosErrorCode::MalformedPayload,
                    "swapchain image index out of bounds",
                );
            };
            img.initialized = true;
            sc.timeline_counter += 1;
            let k = sc.timeline_counter;
            // Honor downgrade if host HPRS previously requested fallback staging (H1).
            let effective_mode = if sc.mode != PresentMode::DirectZeroCopy
                && req.mode == PresentMode::DirectZeroCopy
            {
                sc.mode
            } else {
                req.mode
            };
            (
                sc.surface_id,
                sc.width,
                sc.height,
                sc.vk_format,
                img.vk_image,
                sc.timeline_sync_slot,
                sc.present_id_sync_slot,
                2 * k - 1,
                2 * k,
                sc.timeline_sem,
                effective_mode,
            )
        };

        let bpp = HostSwapchainEntry::bytes_per_pixel(vk_format);
        let Some(stride) = width.checked_mul(bpp) else {
            return self.malformed(true);
        };
        let Some(frame_bytes) = (stride as u64).checked_mul(height as u64) else {
            return self.malformed(true);
        };
        let qkey = self.resolve_queue_key(req.queue_family_index, req.queue_index);
        let q_handle = self.queues[&qkey].queue;

        // H1: Resolve all guest `wait_semaphores` before executing present or readback copy!
        let mut wait_sems: Vec<vk::Semaphore> = Vec::with_capacity(req.wait_semaphores.len());
        let mut wait_stages: Vec<vk::PipelineStageFlags> =
            Vec::with_capacity(req.wait_semaphores.len());
        let mut wait_sem_infos2: Vec<vk::SemaphoreSubmitInfo<'static>> =
            Vec::with_capacity(req.wait_semaphores.len());
        for &wh in &req.wait_semaphores {
            if let Ok(s) = self.semaphores.get(wh) {
                wait_sems.push(s.vk_semaphore);
                wait_stages.push(vk::PipelineStageFlags::ALL_COMMANDS);
                wait_sem_infos2.push(
                    vk::SemaphoreSubmitInfo::default()
                        .semaphore(s.vk_semaphore)
                        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
                );
            }
        }

        let mut stream_pixels = Vec::new();
        let mut ack_pacing = (monotonic_ns(), 0u32, 60_000u32, 500u32, 0u32);

        match active_mode {
            PresentMode::DirectZeroCopy => {
                // Signal render_done_val on swapchain timeline semaphore AFTER waiting on `wait_semaphores`!
                if self.supports_sync2 && self.supports_timeline_sem {
                    let sig = vk::SemaphoreSubmitInfo::default()
                        .semaphore(timeline_sem)
                        .value(render_done_val)
                        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
                    let si = vk::SubmitInfo2::default()
                        .wait_semaphore_infos(&wait_sem_infos2)
                        .signal_semaphore_infos(std::slice::from_ref(&sig));
                    // SAFETY: `q_handle`, `wait_sem_infos2`, and `timeline_sem` belong to `self.device`.
                    let _ = unsafe {
                        self.device
                            .queue_submit2(q_handle, &[si], vk::Fence::null())
                    };
                } else if !wait_sems.is_empty() {
                    let si = vk::SubmitInfo::default()
                        .wait_semaphores(&wait_sems)
                        .wait_dst_stage_mask(&wait_stages);
                    // SAFETY: `q_handle` and `wait_sems` belong to `self.device`.
                    let _ = unsafe { self.device.queue_submit(q_handle, &[si], vk::Fence::null()) };
                }
                if self.present_ipc.is_connected() {
                    let msg = build_present_slot_msg(
                        crate::present::hash_vm_id(&self.vm_id),
                        surface_id,
                        req.present_id,
                        req.image_index,
                        req.flags,
                        render_done_val,
                        encode_done_val,
                        req.guest_submit_ns,
                    );
                    // H1: Inspect `PresentAck` for live pacing telemetry and staging fallback downgrade!
                    if let Ok(Some(ack)) = self.present_ipc.send_present_slot(&msg) {
                        let now_ns = monotonic_ns();
                        let complete_ns = if ack.encode_complete_ns != 0 {
                            ack.encode_complete_ns
                        } else {
                            now_ns
                        };
                        let encode_us = complete_ns
                            .saturating_sub(req.guest_submit_ns)
                            .min(100_000_000)
                            / 1000;
                        ack_pacing = (
                            complete_ns,
                            ack.encoder_queue_depth,
                            if ack.target_refresh_mhz != 0 {
                                ack.target_refresh_mhz
                            } else {
                                60_000
                            },
                            encode_us as u32,
                            ack.reserved,
                        );
                        if ack.status == PRESENT_ACK_STATUS_FALLBACK_STAGING {
                            if let Ok(sc) = self.swapchains.get_mut(req.swapchain_handle) {
                                sc.mode = if !req.readback_buffer_handle.is_null() {
                                    PresentMode::ReadbackShm
                                } else {
                                    PresentMode::ReadbackStream
                                };
                            }
                        }
                    }
                }
            }
            PresentMode::ReadbackShm => {
                // Zero host memcpy: vkCmdCopyImageToBuffer(bufferRowLength=0) directly into guest's
                // COHERENT_SHM VkBuffer handle (Spec 04 §2.6 & H1 buffer size validation)!
                let Some((dst_buf, buf_size)) = self
                    .buffers
                    .get(req.readback_buffer_handle)
                    .ok()
                    .and_then(|b| b.vk_buffer.map(|vb| (vb, b.size)))
                else {
                    return DispatchOutcome::err_reply(
                        vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                        HeliosErrorCode::InvalidHandle,
                        "ReadbackShm requires bound COHERENT_SHM readback_buffer_handle",
                    );
                };
                if buf_size < frame_bytes {
                    return DispatchOutcome::err_reply(
                        vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.as_raw(),
                        HeliosErrorCode::InvalidArenaRef,
                        format!(
                            "ReadbackShm buffer too small: buf_size={buf_size} < frame_bytes={frame_bytes}"
                        ),
                    );
                }
                if let Err(e) = self.copy_image_to_buffer_sync(
                    qkey,
                    vk_image,
                    dst_buf,
                    width,
                    height,
                    &wait_sems,
                    &wait_stages,
                ) {
                    let mut out = DispatchOutcome::err_reply(
                        e.as_raw(),
                        if e == vk::Result::ERROR_DEVICE_LOST {
                            HeliosErrorCode::DeviceLost
                        } else {
                            HeliosErrorCode::InternalError
                        },
                        format!("ReadbackShm copy failed: {e:?}"),
                    );
                    if e == vk::Result::ERROR_DEVICE_LOST {
                        out.async_event = Some(self.mark_device_lost(
                            seq_id,
                            queue_id,
                            op::OP_WSI_PRESENT,
                            status_block,
                        ));
                    }
                    return out;
                }
            }
            PresentMode::ReadbackStream => {
                // Fallback tight-stride staging copy for AF_VSOCK/TCP+TLS without COHERENT_SHM.
                match self.readback_image_to_vec(
                    req.swapchain_handle,
                    qkey,
                    vk_image,
                    width,
                    height,
                    frame_bytes,
                    &wait_sems,
                    &wait_stages,
                ) {
                    Ok(px) => stream_pixels = px,
                    Err(e) => {
                        let mut out = DispatchOutcome::err_reply(
                            e.as_raw(),
                            if e == vk::Result::ERROR_DEVICE_LOST {
                                HeliosErrorCode::DeviceLost
                            } else {
                                HeliosErrorCode::InternalError
                            },
                            format!("ReadbackStream copy failed: {e:?}"),
                        );
                        if e == vk::Result::ERROR_DEVICE_LOST {
                            out.async_event = Some(self.mark_device_lost(
                                seq_id,
                                queue_id,
                                op::OP_WSI_PRESENT,
                                status_block,
                            ));
                        }
                        return out;
                    }
                }
            }
        }

        // Update per-swapchain sync slots + global CL2 present pacing telemetry!
        if let Ok(sc) = self.swapchains.get_mut(req.swapchain_handle) {
            sc.last_completed_present_id = req.present_id;
        }
        if let Some(sb) = status_block {
            if (timeline_sync_slot as usize) < SYNC_SLOT_COUNT {
                sb.write_sync_slot(timeline_sync_slot, encode_done_val);
            }
            if (present_id_sync_slot as usize) < SYNC_SLOT_COUNT {
                sb.write_sync_slot(present_id_sync_slot, req.present_id);
            }
            sb.mirror_present_pacing(
                req.present_id,
                ack_pacing.0,
                ack_pacing.1,
                ack_pacing.2,
                ack_pacing.3,
                ack_pacing.4,
                0,
            );
        }

        if wants_reply || active_mode != PresentMode::DirectZeroCopy {
            let mut w = BinWriter::new();
            let resp = WsiPresentResp {
                vk_result: 0,
                width,
                height,
                stride,
                stream_pixels,
            };
            let _ = resp.encode(&mut w);
            DispatchOutcome::ok_reply(w.into_vec())
        } else {
            DispatchOutcome::none()
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn copy_image_to_buffer_sync(
        &mut self,
        qkey: (u32, u32),
        src_image: vk::Image,
        dst_buf: vk::Buffer,
        width: u32,
        height: u32,
        wait_sems: &[vk::Semaphore],
        wait_stages: &[vk::PipelineStageFlags],
    ) -> Result<(), vk::Result> {
        // H1: Reclaim ring slot via `recycle_sem` BEFORE resetting command buffer!
        let (cb, q) = {
            let qs = self.queues.get_mut(&qkey).expect("queue exists");
            let slot_idx = qs.next_slot % qs.cmd_ring.len();
            let (cb, prev_retire) = qs.cmd_ring[slot_idx];
            if prev_retire > 0 && self.supports_timeline_sem {
                // SAFETY: `qs.recycle_sem` belongs to `self.device`.
                let completed = unsafe { self.device.get_semaphore_counter_value(qs.recycle_sem) }?;
                if completed < prev_retire {
                    let wi = vk::SemaphoreWaitInfo::default()
                        .semaphores(std::slice::from_ref(&qs.recycle_sem))
                        .values(std::slice::from_ref(&prev_retire));
                    // SAFETY: `qs.recycle_sem` is a valid timeline semaphore.
                    match unsafe { self.device.wait_semaphores(&wi, 5_000_000_000) } {
                        Ok(()) => {}
                        Err(vk::Result::TIMEOUT) => {
                            // Retry once before aborting so we never reset an in-flight CB.
                            unsafe { self.device.wait_semaphores(&wi, 5_000_000_000) }?;
                        }
                        Err(e) => return Err(e),
                    }
                }
            }
            qs.cmd_ring[slot_idx] = (cb, 0);
            qs.next_slot = qs.next_slot.wrapping_add(1);
            (cb, qs.queue)
        };
        // SAFETY: `cb` is retired and belongs to a pool with `RESET_COMMAND_BUFFER`.
        unsafe {
            self.device
                .reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())?;
            let bi = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device.begin_command_buffer(cb, &bi)?;

            // H1: Transition from `PRESENT_SRC_KHR` (NOT `UNDEFINED`!) to preserve rendered pixels.
            let to_src = vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .src_access_mask(
                    vk::AccessFlags::MEMORY_WRITE | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                )
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                .image(src_image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            self.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_src],
            );

            let region = vk::BufferImageCopy::default()
                .buffer_offset(0)
                .buffer_row_length(0) // tight stride!
                .buffer_image_height(0)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                });
            self.device.cmd_copy_image_to_buffer(
                cb,
                src_image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                dst_buf,
                &[region],
            );

            let to_present = vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ)
                .image(src_image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            self.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_present],
            );
            self.device.end_command_buffer(cb)?;

            let mut si = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cb));
            if !wait_sems.is_empty() {
                si = si
                    .wait_semaphores(wait_sems)
                    .wait_dst_stage_mask(wait_stages);
            }
            self.device.queue_submit(q, &[si], vk::Fence::null())?;
            self.device.queue_wait_idle(q)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn readback_image_to_vec(
        &mut self,
        sc_handle: HeliosHandle,
        qkey: (u32, u32),
        vk_image: vk::Image,
        width: u32,
        height: u32,
        frame_bytes: u64,
        wait_sems: &[vk::Semaphore],
        wait_stages: &[vk::PipelineStageFlags],
    ) -> Result<Vec<u8>, vk::Result> {
        // Ensure lazy HOST_CACHED staging buffer exists for ReadbackStream.
        let (staging_buf, staging_mem) = {
            let sc = self
                .swapchains
                .get_mut(sc_handle)
                .map_err(|_| vk::Result::ERROR_OUT_OF_DATE_KHR)?;
            if sc.stream_staging_buf == vk::Buffer::null() || sc.stream_staging_size < frame_bytes {
                if sc.stream_staging_buf != vk::Buffer::null() {
                    // SAFETY: Old staging buffer belongs to `self.device`.
                    unsafe {
                        self.device.destroy_buffer(sc.stream_staging_buf, None);
                        self.device.free_memory(sc.stream_staging_mem, None);
                    }
                    sc.stream_staging_buf = vk::Buffer::null();
                    sc.stream_staging_mem = vk::DeviceMemory::null();
                    sc.stream_staging_size = 0;
                }
                let bci = vk::BufferCreateInfo::default()
                    .size(frame_bytes)
                    .usage(vk::BufferUsageFlags::TRANSFER_DST);
                // SAFETY: `bci` is valid.
                let buf = unsafe { self.device.create_buffer(&bci, None)? };
                // SAFETY: `buf` belongs to `self.device`.
                let mr = unsafe { self.device.get_buffer_memory_requirements(buf) };
                let mem_type =
                    if (mr.memory_type_bits & (1u32 << self.host_visible_cached_mem_type)) != 0 {
                        self.host_visible_cached_mem_type
                    } else {
                        mr.memory_type_bits.trailing_zeros().min(31)
                    };
                let ai = vk::MemoryAllocateInfo::default()
                    .allocation_size(mr.size)
                    .memory_type_index(mem_type);
                // SAFETY: `ai` is valid.
                let mem = match unsafe { self.device.allocate_memory(&ai, None) } {
                    Ok(m) => m,
                    Err(e) => {
                        // SAFETY: Clean up `buf` on allocation failure.
                        unsafe {
                            self.device.destroy_buffer(buf, None);
                        }
                        return Err(e);
                    }
                };
                // SAFETY: `buf` and `mem` belong to `self.device`.
                if let Err(e) = unsafe { self.device.bind_buffer_memory(buf, mem, 0) } {
                    // SAFETY: Clean up `buf` and `mem` on bind failure.
                    unsafe {
                        self.device.destroy_buffer(buf, None);
                        self.device.free_memory(mem, None);
                    }
                    return Err(e);
                }
                sc.stream_staging_buf = buf;
                sc.stream_staging_mem = mem;
                sc.stream_staging_size = frame_bytes;
            }
            (sc.stream_staging_buf, sc.stream_staging_mem)
        };

        self.copy_image_to_buffer_sync(
            qkey,
            vk_image,
            staging_buf,
            width,
            height,
            wait_sems,
            wait_stages,
        )?;

        let mut out = vec![0u8; frame_bytes as usize];
        // SAFETY: `staging_mem` is HOST_VISIBLE and sized >= `frame_bytes`.
        unsafe {
            let ptr =
                self.device
                    .map_memory(staging_mem, 0, frame_bytes, vk::MemoryMapFlags::empty())?;
            core::ptr::copy_nonoverlapping(ptr.cast::<u8>(), out.as_mut_ptr(), out.len());
            self.device.unmap_memory(staging_mem);
        }
        Ok(out)
    }

    pub(super) fn handle_wsi_wait_for_present(&self, req: WsiWaitForPresentReq) -> DispatchOutcome {
        let vk_res = match self.swapchains.get(req.swapchain_handle) {
            Ok(sc) if sc.last_completed_present_id >= req.present_id => 0,
            Ok(_) => vk::Result::TIMEOUT.as_raw(),
            Err(_) => vk::Result::ERROR_OUT_OF_DATE_KHR.as_raw(),
        };
        let mut w = BinWriter::new();
        VkResultResp { vk_result: vk_res }.encode(&mut w);
        DispatchOutcome::ok_reply(w.into_vec())
    }

    #[allow(clippy::type_complexity)]
    pub(super) fn prepare_direct_wsi_present(
        &mut self,
        req: &WsiPresentReq,
    ) -> Result<
        (
            Arc<PresentIpcClient>,
            helios_shm::layout::PresentSlot,
            (u32, u32, u32, u16, u16, u64),
        ),
        DispatchOutcome,
    > {
        let (
            surface_id,
            width,
            height,
            vk_format,
            timeline_sync_slot,
            present_id_sync_slot,
            render_done_val,
            encode_done_val,
            timeline_sem,
        ) = {
            let Ok(sc) = self.swapchains.get_mut(req.swapchain_handle) else {
                return Err(DispatchOutcome::err_reply(
                    vk::Result::ERROR_OUT_OF_DATE_KHR.as_raw(),
                    HeliosErrorCode::InvalidHandle,
                    "unknown swapchain handle",
                ));
            };
            let Some(img) = sc.images.get_mut(req.image_index as usize) else {
                return Err(DispatchOutcome::err_reply(
                    vk::Result::ERROR_OUT_OF_DATE_KHR.as_raw(),
                    HeliosErrorCode::MalformedPayload,
                    "swapchain image index out of bounds",
                ));
            };
            img.initialized = true;
            sc.timeline_counter += 1;
            let k = sc.timeline_counter;
            (
                sc.surface_id,
                sc.width,
                sc.height,
                sc.vk_format,
                sc.timeline_sync_slot,
                sc.present_id_sync_slot,
                2 * k - 1,
                2 * k,
                sc.timeline_sem,
            )
        };
        let bpp = HostSwapchainEntry::bytes_per_pixel(vk_format);
        let Some(stride) = width.checked_mul(bpp) else {
            return Err(self.malformed(true));
        };
        let qkey = self.resolve_queue_key(req.queue_family_index, req.queue_index);
        let q_handle = self.queues[&qkey].queue;

        let mut wait_sems: Vec<vk::Semaphore> = Vec::with_capacity(req.wait_semaphores.len());
        let mut wait_stages: Vec<vk::PipelineStageFlags> =
            Vec::with_capacity(req.wait_semaphores.len());
        let mut wait_sem_infos2: Vec<vk::SemaphoreSubmitInfo<'static>> =
            Vec::with_capacity(req.wait_semaphores.len());
        for &wh in &req.wait_semaphores {
            if let Ok(s) = self.semaphores.get(wh) {
                wait_sems.push(s.vk_semaphore);
                wait_stages.push(vk::PipelineStageFlags::ALL_COMMANDS);
                wait_sem_infos2.push(
                    vk::SemaphoreSubmitInfo::default()
                        .semaphore(s.vk_semaphore)
                        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
                );
            }
        }

        if self.supports_sync2 && self.supports_timeline_sem {
            let sig = vk::SemaphoreSubmitInfo::default()
                .semaphore(timeline_sem)
                .value(render_done_val)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
            let si = vk::SubmitInfo2::default()
                .wait_semaphore_infos(&wait_sem_infos2)
                .signal_semaphore_infos(std::slice::from_ref(&sig));
            // SAFETY: `q_handle`, `wait_sem_infos2`, and `timeline_sem` belong to `self.device`.
            let _ = unsafe {
                self.device
                    .queue_submit2(q_handle, &[si], vk::Fence::null())
            };
        } else if !wait_sems.is_empty() {
            let si = vk::SubmitInfo::default()
                .wait_semaphores(&wait_sems)
                .wait_dst_stage_mask(&wait_stages);
            // SAFETY: `q_handle` and `wait_sems` belong to `self.device`.
            let _ = unsafe { self.device.queue_submit(q_handle, &[si], vk::Fence::null()) };
        }

        let msg = build_present_slot_msg(
            crate::present::hash_vm_id(&self.vm_id),
            surface_id,
            req.present_id,
            req.image_index,
            req.flags,
            render_done_val,
            encode_done_val,
            req.guest_submit_ns,
        );
        Ok((
            Arc::clone(&self.present_ipc),
            msg,
            (
                width,
                height,
                stride,
                timeline_sync_slot,
                present_id_sync_slot,
                encode_done_val,
            ),
        ))
    }

    pub(super) fn finish_direct_wsi_present(
        &mut self,
        req: &WsiPresentReq,
        meta: (u32, u32, u32, u16, u16, u64),
        ack_opt: Option<helios_shm::layout::PresentAck>,
        wants_reply: bool,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let (width, height, stride, timeline_sync_slot, present_id_sync_slot, encode_done_val) =
            meta;
        let mut ack_pacing = (monotonic_ns(), 0u32, 60_000u32, 500u32, 0u32);
        if let Some(ack) = ack_opt {
            let now_ns = monotonic_ns();
            let complete_ns = if ack.encode_complete_ns != 0 {
                ack.encode_complete_ns
            } else {
                now_ns
            };
            let encode_us = complete_ns
                .saturating_sub(req.guest_submit_ns)
                .min(100_000_000)
                / 1000;
            ack_pacing = (
                complete_ns,
                ack.encoder_queue_depth,
                if ack.target_refresh_mhz != 0 {
                    ack.target_refresh_mhz
                } else {
                    60_000
                },
                encode_us as u32,
                ack.reserved,
            );
            if ack.status == PRESENT_ACK_STATUS_FALLBACK_STAGING {
                if let Ok(sc) = self.swapchains.get_mut(req.swapchain_handle) {
                    sc.mode = if !req.readback_buffer_handle.is_null() {
                        PresentMode::ReadbackShm
                    } else {
                        PresentMode::ReadbackStream
                    };
                }
            }
        }

        if let Ok(sc) = self.swapchains.get_mut(req.swapchain_handle) {
            sc.last_completed_present_id = req.present_id;
        }
        if let Some(sb) = status_block {
            if (timeline_sync_slot as usize) < SYNC_SLOT_COUNT {
                sb.write_sync_slot(timeline_sync_slot, encode_done_val);
            }
            if (present_id_sync_slot as usize) < SYNC_SLOT_COUNT {
                sb.write_sync_slot(present_id_sync_slot, req.present_id);
            }
            sb.mirror_present_pacing(
                req.present_id,
                ack_pacing.0,
                ack_pacing.1,
                ack_pacing.2,
                ack_pacing.3,
                ack_pacing.4,
                0,
            );
        }

        if wants_reply {
            let mut w = BinWriter::new();
            let resp = WsiPresentResp {
                vk_result: 0,
                width,
                height,
                stride,
                stream_pixels: Vec::new(),
            };
            let _ = resp.encode(&mut w);
            DispatchOutcome::ok_reply(w.into_vec())
        } else {
            DispatchOutcome::none()
        }
    }
}

//! Host `ReadbackShm` / `ReadbackStream` GPU image-to-buffer copy, async 2-slot pipelined
//! `ReadbackShm`, and unlocked sync `ReadbackShm` presentation helpers.

use super::*;
use helios_proto::present::{
    PIXEL_ENCODING_RAW, WSI_PRESENT_FLAG_ALLOW_RLE4, WSI_PRESENT_FLAG_ALLOW_SHM_DELTA,
    WSI_PRESENT_FLAG_FULL_FRAME,
};

pub(super) struct SyncReadbackMeta {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) stride: u32,
    pub(super) frame_bytes: u64,
    pub(super) bpp: u32,
    pub(super) timeline_sync_slot: u16,
    pub(super) present_id_sync_slot: u16,
    pub(super) encode_done_val: u64,
    pub(super) shm_binding: Option<(u16, u64)>,
}

impl VmVkDevice {
    /// Resolves `req.readback_buffer_handle` and validates its capacity against `frame_bytes`.
    pub(super) fn resolve_readback_shm_buffer(
        &self,
        req: &WsiPresentReq,
        frame_bytes: u64,
        active_mode: PresentMode,
    ) -> Result<(vk::Buffer, Option<(u16, u64)>), DispatchOutcome> {
        let Some((dst_buf, buf_size, shm_binding)) = self
            .buffers
            .get(req.readback_buffer_handle)
            .ok()
            .and_then(|b| b.vk_buffer.map(|vb| (vb, b.size, b.shm_binding)))
        else {
            let diag = match self.buffers.get(req.readback_buffer_handle) {
                Ok(b) => format!(
                    "exists=true has_vk_buf={} bound_to_shm={} size={}",
                    b.vk_buffer.is_some(),
                    b.bound_to_shm,
                    b.size
                ),
                Err(e) => format!("exists=false err={e:?}"),
            };
            return Err(DispatchOutcome::err_reply(
                vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                HeliosErrorCode::InvalidHandle,
                format!(
                    "ReadbackShm requires bound COHERENT_SHM readback_buffer_handle \
                     (handle={:#x}, {diag}, req_mode={:?}, active_mode={:?})",
                    req.readback_buffer_handle.raw(),
                    req.mode,
                    active_mode
                ),
            ));
        };
        if buf_size < frame_bytes {
            return Err(DispatchOutcome::err_reply(
                vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.as_raw(),
                HeliosErrorCode::InvalidArenaRef,
                format!(
                    "ReadbackShm buffer too small: buf_size={buf_size} < frame_bytes={frame_bytes}"
                ),
            ));
        }
        Ok((dst_buf, shm_binding))
    }

    /// Records `PRESENT_SRC -> TRANSFER_SRC -> vkCmdCopyImageToBuffer -> PRESENT_SRC + HOST_READ`
    /// onto a recycled queue command buffer.
    fn record_image_to_buffer_copy_cb(
        &mut self,
        qkey: (u32, u32),
        src_image: vk::Image,
        dst_buf: vk::Buffer,
        width: u32,
        height: u32,
    ) -> Result<(usize, vk::CommandBuffer, vk::Queue), vk::Result> {
        // H1: Reclaim ring slot via `recycle_sem` BEFORE resetting command buffer!
        let (slot_idx, cb, q) = {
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
            (slot_idx, cb, qs.queue)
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
                .dst_access_mask(vk::AccessFlags::empty())
                .image(src_image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            let host_visible = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);
            self.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[host_visible],
                &[],
                &[to_present],
            );
            self.device.end_command_buffer(cb)?;
        }
        Ok((slot_idx, cb, q))
    }

    /// Submits an async `vkCmdCopyImageToBuffer` signaling `qs.recycle_sem @ rv` and optional
    /// `extra_signal` (`(sc.timeline_sem, encode_done_val)`), returning `(device, recycle_sem, rv)`
    /// for unlocked timeline waiting or async `RetirePoller` retirement.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn submit_image_to_buffer_copy_async(
        &mut self,
        qkey: (u32, u32),
        src_image: vk::Image,
        dst_buf: vk::Buffer,
        width: u32,
        height: u32,
        wait_sems: &[vk::Semaphore],
        wait_stages: &[vk::PipelineStageFlags],
        wait_sem_infos2: &[vk::SemaphoreSubmitInfo<'static>],
        extra_signal: Option<(vk::Semaphore, u64)>,
    ) -> Result<(Arc<ash::Device>, vk::Semaphore, u64), vk::Result> {
        let (slot_idx, cb, q) =
            self.record_image_to_buffer_copy_cb(qkey, src_image, dst_buf, width, height)?;
        let (recycle_sem, rv) = {
            let qs = self.queues.get_mut(&qkey).expect("queue exists");
            let rv = qs.next_retire_val;
            qs.next_retire_val = qs.next_retire_val.wrapping_add(1).max(1);
            qs.cmd_ring[slot_idx] = (cb, rv);
            (qs.recycle_sem, rv)
        };
        if self.supports_sync2 {
            let cb_info = vk::CommandBufferSubmitInfo::default().command_buffer(cb);
            let mut sig_infos = [
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(recycle_sem)
                    .value(rv)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
                vk::SemaphoreSubmitInfo::default(),
            ];
            let sig_count = if let Some((tsem, tval)) = extra_signal {
                sig_infos[1] = vk::SemaphoreSubmitInfo::default()
                    .semaphore(tsem)
                    .value(tval)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
                2
            } else {
                1
            };
            let si = vk::SubmitInfo2::default()
                .wait_semaphore_infos(wait_sem_infos2)
                .command_buffer_infos(std::slice::from_ref(&cb_info))
                .signal_semaphore_infos(&sig_infos[..sig_count]);
            // SAFETY: All handles belong to `self.device`.
            unsafe {
                self.device.queue_submit2(q, &[si], vk::Fence::null())?;
            }
        } else {
            let mut sig_sems = [recycle_sem, vk::Semaphore::null()];
            let mut sig_vals = [rv, 0u64];
            let sig_count = if let Some((tsem, tval)) = extra_signal {
                sig_sems[1] = tsem;
                sig_vals[1] = tval;
                2
            } else {
                1
            };
            let wait_vals = vec![0u64; wait_sems.len()];
            let mut tl = vk::TimelineSemaphoreSubmitInfo::default()
                .wait_semaphore_values(&wait_vals)
                .signal_semaphore_values(&sig_vals[..sig_count]);
            let mut si = vk::SubmitInfo::default()
                .command_buffers(std::slice::from_ref(&cb))
                .signal_semaphores(&sig_sems[..sig_count])
                .push_next(&mut tl);
            if !wait_sems.is_empty() {
                si = si
                    .wait_semaphores(wait_sems)
                    .wait_dst_stage_mask(wait_stages);
            }
            // SAFETY: All handles belong to `self.device`.
            unsafe {
                self.device.queue_submit(q, &[si], vk::Fence::null())?;
            }
        }
        Ok((Arc::clone(&self.device), recycle_sem, rv))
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
        readback_fence: vk::Fence,
    ) -> Result<(), vk::Result> {
        let (_slot_idx, cb, q) =
            self.record_image_to_buffer_copy_cb(qkey, src_image, dst_buf, width, height)?;
        let mut si = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cb));
        if !wait_sems.is_empty() {
            si = si
                .wait_semaphores(wait_sems)
                .wait_dst_stage_mask(wait_stages);
        }
        // SAFETY: `q`, `cb`, `wait_sems`, and `readback_fence` belong to `self.device`.
        unsafe {
            if readback_fence != vk::Fence::null() {
                self.device.reset_fences(&[readback_fence])?;
                self.device.queue_submit(q, &[si], readback_fence)?;
                match self
                    .device
                    .wait_for_fences(&[readback_fence], true, 5_000_000_000)
                {
                    Ok(()) => {}
                    Err(vk::Result::TIMEOUT) => {
                        self.device
                            .wait_for_fences(&[readback_fence], true, 5_000_000_000)?;
                    }
                    Err(e) => return Err(e),
                }
            } else {
                self.device.queue_submit(q, &[si], vk::Fence::null())?;
                self.device.queue_wait_idle(q)?;
            }
        }
        Ok(())
    }

    /// Fire-and-forget 2-slot pipelined `ReadbackShm` present: submits `vkCmdCopyImageToBuffer`
    /// signaling `sc.timeline_sem @ encode_done_val` and registers completion with `RetirePoller`
    /// (zero host blocking wait, zero CPU dirty-diff, zero sync RTT).
    pub(super) fn handle_async_readback_shm_present(
        &mut self,
        req: &WsiPresentReq,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let (
            width,
            height,
            vk_format,
            vk_image,
            timeline_sync_slot,
            present_id_sync_slot,
            encode_done_val,
            timeline_sem,
        ) = {
            let Ok(sc) = self.swapchains.get_mut(req.swapchain_handle) else {
                return DispatchOutcome::none();
            };
            let Some(img) = sc.images.get_mut(req.image_index as usize) else {
                return DispatchOutcome::none();
            };
            img.initialized = true;
            sc.timeline_counter += 1;
            let k = sc.timeline_counter;
            sc.last_completed_present_id = req.present_id;
            (
                sc.width,
                sc.height,
                sc.vk_format,
                img.vk_image,
                sc.timeline_sync_slot,
                sc.present_id_sync_slot,
                2 * k,
                sc.timeline_sem,
            )
        };
        let bpp = HostSwapchainEntry::bytes_per_pixel(vk_format);
        let Some(frame_bytes) = width
            .checked_mul(bpp)
            .and_then(|s| (s as u64).checked_mul(height as u64))
        else {
            return DispatchOutcome::none();
        };
        let (dst_buf, _) =
            match self.resolve_readback_shm_buffer(req, frame_bytes, PresentMode::ReadbackShm) {
                Ok(v) => v,
                Err(_) => return DispatchOutcome::none(),
            };
        let qkey = self.resolve_queue_key(req.queue_family_index, req.queue_index);
        let (wait_sems, wait_stages, wait_sem_infos2) =
            self.resolve_present_wait_sems(&req.wait_semaphores);
        if let Err(e) = self.submit_image_to_buffer_copy_async(
            qkey,
            vk_image,
            dst_buf,
            width,
            height,
            &wait_sems,
            &wait_stages,
            &wait_sem_infos2,
            Some((timeline_sem, encode_done_val)),
        ) {
            if e == vk::Result::ERROR_DEVICE_LOST {
                return DispatchOutcome {
                    reply: None,
                    async_event: Some(self.mark_device_lost(
                        seq_id,
                        queue_id,
                        op::OP_WSI_PRESENT,
                        status_block,
                    )),
                };
            }
            return DispatchOutcome::none();
        }
        let slot_writes = Self::build_wsi_slot_writes(
            timeline_sync_slot,
            encode_done_val,
            present_id_sync_slot,
            req.present_id,
        );
        if let Some(ref poller) = self.retire_poller {
            poller.enqueue_timeline_slots(timeline_sem, encode_done_val, slot_writes);
        }
        DispatchOutcome::none()
    }

    /// Stage 1 of unlocked sync `ReadbackShm`: submits `vkCmdCopyImageToBuffer` under `dev_mutex`,
    /// returning `(vk_device, recycle_sem, retire_val, meta)` so `dispatch_with_mutex` can DROP
    /// `dev_mutex` across the GPU/DMA wait!
    #[allow(clippy::type_complexity)]
    pub(super) fn prepare_sync_readback_shm(
        &mut self,
        req: &WsiPresentReq,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> Result<(Arc<ash::Device>, vk::Semaphore, u64, SyncReadbackMeta), DispatchOutcome> {
        let (
            width,
            height,
            vk_format,
            vk_image,
            timeline_sync_slot,
            present_id_sync_slot,
            encode_done_val,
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
                sc.width,
                sc.height,
                sc.vk_format,
                img.vk_image,
                sc.timeline_sync_slot,
                sc.present_id_sync_slot,
                2 * k,
            )
        };
        let bpp = HostSwapchainEntry::bytes_per_pixel(vk_format);
        let Some(stride) = width.checked_mul(bpp) else {
            return Err(self.malformed(true));
        };
        let Some(frame_bytes) = (stride as u64).checked_mul(height as u64) else {
            return Err(self.malformed(true));
        };
        let (dst_buf, shm_binding) =
            self.resolve_readback_shm_buffer(req, frame_bytes, PresentMode::ReadbackShm)?;
        let qkey = self.resolve_queue_key(req.queue_family_index, req.queue_index);
        let (wait_sems, wait_stages, wait_sem_infos2) =
            self.resolve_present_wait_sems(&req.wait_semaphores);
        let (vk_dev, recycle_sem, rv) = match self.submit_image_to_buffer_copy_async(
            qkey,
            vk_image,
            dst_buf,
            width,
            height,
            &wait_sems,
            &wait_stages,
            &wait_sem_infos2,
            None,
        ) {
            Ok(v) => v,
            Err(e) => {
                let mut out = DispatchOutcome::err_reply(
                    e.as_raw(),
                    if e == vk::Result::ERROR_DEVICE_LOST {
                        HeliosErrorCode::DeviceLost
                    } else {
                        HeliosErrorCode::InternalError
                    },
                    format!("ReadbackShm copy submit failed: {e:?}"),
                );
                if e == vk::Result::ERROR_DEVICE_LOST {
                    out.async_event = Some(self.mark_device_lost(
                        seq_id,
                        queue_id,
                        op::OP_WSI_PRESENT,
                        status_block,
                    ));
                }
                return Err(out);
            }
        };
        Ok((
            vk_dev,
            recycle_sem,
            rv,
            SyncReadbackMeta {
                width,
                height,
                stride,
                frame_bytes,
                bpp,
                timeline_sync_slot,
                present_id_sync_slot,
                encode_done_val,
                shm_binding,
            },
        ))
    }

    /// Stage 2 of unlocked sync `ReadbackShm` (after `dev_mutex` is re-acquired post-GPU wait).
    pub(super) fn finish_sync_readback_shm(
        &mut self,
        req: &WsiPresentReq,
        meta: SyncReadbackMeta,
        wait_res: Result<(), vk::Result>,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        if let Err(e) = wait_res {
            let mut out = DispatchOutcome::err_reply(
                e.as_raw(),
                if e == vk::Result::ERROR_DEVICE_LOST {
                    HeliosErrorCode::DeviceLost
                } else {
                    HeliosErrorCode::InternalError
                },
                format!("ReadbackShm GPU wait failed: {e:?}"),
            );
            if e == vk::Result::ERROR_DEVICE_LOST {
                out.async_event =
                    Some(self.mark_device_lost(seq_id, queue_id, op::OP_WSI_PRESENT, status_block));
            }
            return out;
        }
        let mut pixel_encoding = PIXEL_ENCODING_RAW;
        let mut dirty_y_start = 0u32;
        let mut dirty_y_end = meta.height;
        let mut shm_payload_len = 0u32;

        if (req.flags & WSI_PRESENT_FLAG_ALLOW_SHM_DELTA) != 0 {
            if let Some((slab_id, slab_off)) = meta.shm_binding {
                let ptr_opt = self.coherent_shm.as_ref().and_then(|c| {
                    let slab = c.get_slab(slab_id)?;
                    let end = slab_off.checked_add(meta.frame_bytes)?;
                    (end <= slab.size && !slab.host_ptr.is_null())
                        .then(|| unsafe { slab.host_ptr.add(slab_off as usize) })
                });
                if let (Some(shm_ptr), Ok(sc)) =
                    (ptr_opt, self.swapchains.get_mut(req.swapchain_handle))
                {
                    // SAFETY: Queue timeline semaphore signaled after `TRANSFER_WRITE -> HOST_READ`,
                    // and `[slab_off..slab_off+meta.frame_bytes]` is verified within `slab.size`.
                    let shm_slice = unsafe {
                        core::slice::from_raw_parts_mut(shm_ptr, meta.frame_bytes as usize)
                    };
                    let delta = sc.compute_readback_shm_delta(
                        shm_slice,
                        meta.stride,
                        meta.height,
                        meta.bpp,
                        (req.flags & WSI_PRESENT_FLAG_ALLOW_RLE4) != 0,
                        (req.flags & WSI_PRESENT_FLAG_FULL_FRAME) != 0,
                    );
                    pixel_encoding = delta.pixel_encoding;
                    dirty_y_start = delta.dirty_y_start;
                    dirty_y_end = delta.dirty_y_end;
                    shm_payload_len = delta.shm_payload_len;
                }
            }
        }

        if let Ok(sc) = self.swapchains.get_mut(req.swapchain_handle) {
            sc.last_completed_present_id = req.present_id;
        }
        if let Some(sb) = status_block {
            if (meta.timeline_sync_slot as usize) < SYNC_SLOT_COUNT {
                sb.write_sync_slot(meta.timeline_sync_slot, meta.encode_done_val);
            }
            if (meta.present_id_sync_slot as usize) < SYNC_SLOT_COUNT {
                sb.write_sync_slot(meta.present_id_sync_slot, req.present_id);
            }
            sb.mirror_present_pacing(req.present_id, monotonic_ns(), 0, 60_000, 500, 0, 0);
        }

        let mut w = BinWriter::with_capacity(44);
        let resp = WsiPresentResp {
            vk_result: 0,
            width: meta.width,
            height: meta.height,
            stride: meta.stride,
            stream_pixels: Vec::new(),
            pixel_encoding,
            dirty_y_start,
            dirty_y_end,
            shm_payload_len,
        };
        let _ = resp.encode(&mut w);
        DispatchOutcome::ok_reply(w.into_vec())
    }
}

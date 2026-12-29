//! WSI frame presentation, synchronous `ReadbackShm` copy/readback, and direct HPRS present submit.

use super::*;
use helios_proto::present::{
    PIXEL_ENCODING_RAW, PRESENT_ACK_STATUS_OK, WSI_PRESENT_FLAG_ALLOW_RLE4,
    WSI_PRESENT_FLAG_ALLOW_SHM_DELTA, WSI_PRESENT_FLAG_ASYNC_READBACK, WSI_PRESENT_FLAG_FULL_FRAME,
};

/// Mask preserving HPRS `PresentSlot::flags` bits (`0..=11`) while stripping guest-only
/// `WSI_PRESENT_FLAG_*` bits (`12..=15`).
const HPRS_PRESENT_FLAGS_MASK: u16 = 0x0FFF;

pub(super) struct DirectPresentMeta {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) stride: u32,
    pub(super) timeline_sync_slot: u16,
    pub(super) present_id_sync_slot: u16,
    pub(super) encode_done_val: u64,
    pub(super) timeline_sem: vk::Semaphore,
    /// Host `monotonic_ns()` timestamp captured immediately before sending `PresentSlot` over HPRS
    /// so `last_encode_us` is measured on a single host monotonic clock (never cross-VM).
    pub(super) host_submit_ns: u64,
    /// Diagnostic label for `[RETIRE-WATCHDOG]` if this present stalls > 3s.
    pub(super) diag_label: String,
}

/// Computes host-side present/encode roundtrip duration in microseconds from two timestamps on the
/// same host monotonic clock, capped at `100_000` us (`100 ms`).
#[inline]
pub(crate) fn compute_host_encode_us(host_submit_ns: u64, now_ns: u64) -> u32 {
    (now_ns.saturating_sub(host_submit_ns).min(100_000_000) / 1000) as u32
}

/// Returns `true` when `helios-host` must host-signal `timeline_sem` to at least `encode_done_val`
/// because `infinigpu-host` did NOT accept the slot for GPU/NVENC timeline signaling (e.g.
/// `PRESENT_ACK_STATUS_FALLBACK_STAGING`, error ack, or IPC disconnect).
#[inline]
pub(crate) fn should_host_signal_timeline_after_ack(ack_status: Option<u16>) -> bool {
    ack_status != Some(PRESENT_ACK_STATUS_OK)
}

impl VmVkDevice {
    /// Host-signals a swapchain timeline semaphore to at least `target` when its current counter
    /// is behind, ensuring external CUDA waiters (`infinigpu-host`) and `RetirePoller` unblock
    /// immediately on swapchain teardown or failed/OOM direct present submits.
    pub(super) fn signal_timeline_semaphore_to_at_least(&self, sem: vk::Semaphore, target: u64) {
        if !self.supports_timeline_sem || sem == vk::Semaphore::null() || target == 0 {
            return;
        }
        // SAFETY: `sem` is a valid timeline `VkSemaphore` owned by `self.device`.
        let current = unsafe { self.device.get_semaphore_counter_value(sem) }.unwrap_or(0);
        if current < target {
            let info = vk::SemaphoreSignalInfo::default()
                .semaphore(sem)
                .value(target);
            // SAFETY: `sem` belongs to `self.device` and `target > current`.
            let _ = unsafe { self.device.signal_semaphore(&info) };
        }
    }

    pub(super) fn resolve_present_wait_sems(
        &self,
        wait_handles: &[HeliosHandle],
    ) -> (
        Vec<vk::Semaphore>,
        Vec<vk::PipelineStageFlags>,
        Vec<vk::SemaphoreSubmitInfo<'static>>,
    ) {
        let mut wait_sems = Vec::with_capacity(wait_handles.len());
        let mut wait_stages = Vec::with_capacity(wait_handles.len());
        let mut wait_sem_infos2 = Vec::with_capacity(wait_handles.len());
        for &wh in wait_handles {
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
        (wait_sems, wait_stages, wait_sem_infos2)
    }

    pub(super) fn build_wsi_slot_writes(
        timeline_sync_slot: u16,
        encode_done_val: u64,
        present_id_sync_slot: u16,
        present_id: u64,
    ) -> Vec<(u16, u64)> {
        let mut slots = Vec::with_capacity(2);
        if (timeline_sync_slot as usize) < SYNC_SLOT_COUNT {
            slots.push((timeline_sync_slot, encode_done_val));
        }
        if (present_id_sync_slot as usize) < SYNC_SLOT_COUNT && present_id > 0 {
            slots.push((present_id_sync_slot, present_id));
        }
        slots
    }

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
            let vk_image = img.vk_image;
            sc.timeline_counter += 1;
            let k = sc.timeline_counter;
            // Honor downgrade ONLY if host HPRS previously requested fallback staging (H1).
            let effective_mode = sc.effective_present_mode(req.mode);
            (
                sc.surface_id,
                sc.width,
                sc.height,
                sc.vk_format,
                vk_image,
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

        let (wait_sems, wait_stages, wait_sem_infos2) =
            self.resolve_present_wait_sems(&req.wait_semaphores);

        let mut stream_pixels = Vec::new();
        let mut pixel_encoding = PIXEL_ENCODING_RAW;
        let mut dirty_y_start = 0u32;
        let mut dirty_y_end = height;
        let mut shm_payload_len = 0u32;
        let mut ack_pacing = (monotonic_ns(), 0u32, 60_000u32, 500u32, 0u32);

        match active_mode {
            PresentMode::DirectZeroCopy => {
                // Signal render_done_val on swapchain timeline semaphore AFTER waiting on `wait_semaphores`
                // AND the previous frame's `encode_done_val` (`render_done_val - 1 = 2*(k-1)`) so Vulkan's
                // `2k-1` signal can NEVER overtake CUDA's `2*(k-1)` signal (VUID-vkQueueSubmit-pSignalSemaphores-03264).
                if self.supports_sync2 && self.supports_timeline_sem {
                    let mut all_waits = wait_sem_infos2.clone();
                    if render_done_val > 1 {
                        all_waits.push(
                            vk::SemaphoreSubmitInfo::default()
                                .semaphore(timeline_sem)
                                .value(render_done_val - 1)
                                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
                        );
                    }
                    let sig = vk::SemaphoreSubmitInfo::default()
                        .semaphore(timeline_sem)
                        .value(render_done_val)
                        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
                    let si = vk::SubmitInfo2::default()
                        .wait_semaphore_infos(&all_waits)
                        .signal_semaphore_infos(std::slice::from_ref(&sig));
                    // SAFETY: `q_handle`, `wait_sem_infos2`, and `timeline_sem` belong to `self.device`.
                    if let Err(e) = unsafe {
                        self.device
                            .queue_submit2(q_handle, &[si], vk::Fence::null())
                    } {
                        log::warn!(
                            "helios-host: direct present queue_submit2 failed surface_id={surface_id} render_done={render_done_val}: {e:?}; signaling timeline_sem to {encode_done_val}"
                        );
                        self.signal_timeline_semaphore_to_at_least(timeline_sem, encode_done_val);
                        let mut out = DispatchOutcome::err_reply(
                            e.as_raw(),
                            if e == vk::Result::ERROR_DEVICE_LOST {
                                HeliosErrorCode::DeviceLost
                            } else {
                                HeliosErrorCode::InternalError
                            },
                            format!("direct present queue_submit2 failed: {e:?}"),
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
                        req.flags & HPRS_PRESENT_FLAGS_MASK,
                        render_done_val,
                        encode_done_val,
                        req.guest_submit_ns,
                    );
                    let host_submit_ns = monotonic_ns();
                    let mut ack_status = None;
                    // H1: Inspect `PresentAck` for live pacing telemetry and staging fallback downgrade!
                    if let Ok(Some(ack)) = self.present_ipc.send_present_slot(&msg) {
                        ack_status = Some(ack.status);
                        let now_ns = monotonic_ns();
                        let complete_ns = if ack.encode_complete_ns != 0 {
                            ack.encode_complete_ns
                        } else {
                            now_ns
                        };
                        let encode_us = compute_host_encode_us(host_submit_ns, now_ns);
                        ack_pacing = (
                            complete_ns,
                            ack.encoder_queue_depth,
                            if ack.target_refresh_mhz != 0 {
                                ack.target_refresh_mhz
                            } else {
                                60_000
                            },
                            encode_us,
                            ack.reserved,
                        );
                        if ack.status == PRESENT_ACK_STATUS_FALLBACK_STAGING {
                            if let Ok(sc) = self.swapchains.get_mut(req.swapchain_handle) {
                                sc.hprs_downgraded = true;
                                sc.mode = if !req.readback_buffer_handle.is_null() {
                                    PresentMode::ReadbackShm
                                } else {
                                    PresentMode::ReadbackStream
                                };
                            }
                        }
                    }
                    if should_host_signal_timeline_after_ack(ack_status) {
                        self.signal_timeline_semaphore_to_at_least(timeline_sem, encode_done_val);
                    }
                } else {
                    self.signal_timeline_semaphore_to_at_least(timeline_sem, encode_done_val);
                }
            }
            PresentMode::ReadbackShm => {
                // Zero host memcpy: vkCmdCopyImageToBuffer(bufferRowLength=0) directly into guest's
                // COHERENT_SHM VkBuffer handle (Spec 04 §2.6 & H1 buffer size validation)!
                let (dst_buf, shm_binding) =
                    match self.resolve_readback_shm_buffer(&req, frame_bytes, active_mode) {
                        Ok(v) => v,
                        Err(e) => return e,
                    };
                // Async 2-slot pipelined ReadbackShm fallback when invoked via `dispatch_packet`.
                if !wants_reply
                    && (req.flags & WSI_PRESENT_FLAG_ASYNC_READBACK) != 0
                    && self.supports_timeline_sem
                    && self.shm_keepalive.is_some()
                    && self.retire_poller.is_some()
                {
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
                        let mut out = DispatchOutcome::err_reply(
                            e.as_raw(),
                            if e == vk::Result::ERROR_DEVICE_LOST {
                                HeliosErrorCode::DeviceLost
                            } else {
                                HeliosErrorCode::InternalError
                            },
                            format!("Async ReadbackShm copy failed: {e:?}"),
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
                    if let Ok(sc) = self.swapchains.get_mut(req.swapchain_handle) {
                        sc.last_completed_present_id = req.present_id;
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
                    return DispatchOutcome::none();
                }
                let readback_fence =
                    match self.ensure_swapchain_readback_fence(req.swapchain_handle) {
                        Ok(f) => f,
                        Err(e) => {
                            return DispatchOutcome::err_reply(
                                e.as_raw(),
                                HeliosErrorCode::InternalError,
                                format!("ReadbackShm fence create failed: {e:?}"),
                            );
                        }
                    };
                if let Err(e) = self.copy_image_to_buffer_sync(
                    qkey,
                    vk_image,
                    dst_buf,
                    width,
                    height,
                    &wait_sems,
                    &wait_stages,
                    readback_fence,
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
                if (req.flags & WSI_PRESENT_FLAG_ALLOW_SHM_DELTA) != 0 {
                    if let Some((slab_id, slab_off)) = shm_binding {
                        let ptr_opt = self.coherent_shm.as_ref().and_then(|c| {
                            let slab = c.get_slab(slab_id)?;
                            let end = slab_off.checked_add(frame_bytes)?;
                            (end <= slab.size && !slab.host_ptr.is_null())
                                .then(|| unsafe { slab.host_ptr.add(slab_off as usize) })
                        });
                        if let (Some(shm_ptr), Ok(sc)) =
                            (ptr_opt, self.swapchains.get_mut(req.swapchain_handle))
                        {
                            // SAFETY: `copy_image_to_buffer_sync` signaled `readback_fence` after
                            // `TRANSFER_WRITE -> HOST_READ`, and `[slab_off..slab_off+frame_bytes]`
                            // is verified within `slab.size`.
                            let shm_slice = unsafe {
                                core::slice::from_raw_parts_mut(shm_ptr, frame_bytes as usize)
                            };
                            let delta = sc.compute_readback_shm_delta(
                                shm_slice,
                                stride,
                                height,
                                bpp,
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
            }
            PresentMode::ReadbackStream => {
                // Fallback tight-stride staging copy for AF_VSOCK/TCP+TLS without COHERENT_SHM.
                let allow_rle4 = (req.flags & WSI_PRESENT_FLAG_ALLOW_RLE4) != 0 && bpp == 4;
                match self.readback_image_to_vec(
                    req.swapchain_handle,
                    qkey,
                    vk_image,
                    width,
                    height,
                    frame_bytes,
                    allow_rle4,
                    &wait_sems,
                    &wait_stages,
                ) {
                    Ok((px, enc)) => {
                        stream_pixels = px;
                        pixel_encoding = enc;
                    }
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
            let mut w = BinWriter::with_capacity(44 + stream_pixels.len());
            let resp = WsiPresentResp {
                vk_result: 0,
                width,
                height,
                stride,
                stream_pixels,
                pixel_encoding,
                dirty_y_start,
                dirty_y_end,
                shm_payload_len,
            };
            let _ = resp.encode(&mut w);
            DispatchOutcome::ok_reply(w.into_vec())
        } else {
            DispatchOutcome::none()
        }
    }

    pub(super) fn prepare_direct_wsi_present(
        &mut self,
        req: &WsiPresentReq,
    ) -> Result<
        (
            Arc<PresentIpcClient>,
            helios_shm::layout::PresentSlot,
            DirectPresentMeta,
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
        let (wait_sems, wait_stages, wait_sem_infos2) =
            self.resolve_present_wait_sems(&req.wait_semaphores);

        // Enforce strict GPU-side timeline monotonicity (`2*(k-1) < 2k-1 < 2k`): wait on the
        // previous frame's `encode_done_val` (`render_done_val - 1`) before signaling `render_done_val`
        // so pipelined Vulkan `2k-1` signals can NEVER overtake `infinigpu-host` CUDA `2*(k-1)` signals
        // and get clobbered backwards on NVIDIA (VUID-vkQueueSubmit-pSignalSemaphores-03264).
        if self.supports_sync2 && self.supports_timeline_sem {
            let mut all_waits = wait_sem_infos2.clone();
            if render_done_val > 1 {
                all_waits.push(
                    vk::SemaphoreSubmitInfo::default()
                        .semaphore(timeline_sem)
                        .value(render_done_val - 1)
                        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
                );
            }
            let sig = vk::SemaphoreSubmitInfo::default()
                .semaphore(timeline_sem)
                .value(render_done_val)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
            let si = vk::SubmitInfo2::default()
                .wait_semaphore_infos(&all_waits)
                .signal_semaphore_infos(std::slice::from_ref(&sig));
            // SAFETY: `q_handle`, `wait_sem_infos2`, and `timeline_sem` belong to `self.device`.
            if let Err(e) = unsafe {
                self.device
                    .queue_submit2(q_handle, &[si], vk::Fence::null())
            } {
                log::warn!(
                    "helios-host: direct present queue_submit2 failed surface_id={surface_id} render_done={render_done_val}: {e:?}; signaling timeline_sem to {encode_done_val}"
                );
                self.signal_timeline_semaphore_to_at_least(timeline_sem, encode_done_val);
                return Err(DispatchOutcome::err_reply(
                    e.as_raw(),
                    if e == vk::Result::ERROR_DEVICE_LOST {
                        HeliosErrorCode::DeviceLost
                    } else {
                        HeliosErrorCode::InternalError
                    },
                    format!("direct present queue_submit2 failed: {e:?}"),
                ));
            }
        } else if !wait_sems.is_empty() {
            let si = vk::SubmitInfo::default()
                .wait_semaphores(&wait_sems)
                .wait_dst_stage_mask(&wait_stages);
            // SAFETY: `q_handle` and `wait_sems` belong to `self.device`.
            let _ = unsafe { self.device.queue_submit(q_handle, &[si], vk::Fence::null()) };
        }

        let cur_before = if self.supports_timeline_sem {
            // SAFETY: `timeline_sem` is a valid timeline semaphore on `self.device`.
            unsafe { self.device.get_semaphore_counter_value(timeline_sem) }.ok()
        } else {
            None
        };
        let diag_label = format!(
            "direct surf={} pid={} q={:?} cur_before={:?} rd={} ed={} wsems={:?}(resolved={})",
            surface_id,
            req.present_id,
            qkey,
            cur_before,
            render_done_val,
            encode_done_val,
            req.wait_semaphores,
            wait_sem_infos2.len()
        );

        if let Some(ref poller) = self.retire_poller {
            poller.record_sync_op(format!("PRESENT {}", diag_label));
        }

        let msg = build_present_slot_msg(
            crate::present::hash_vm_id(&self.vm_id),
            surface_id,
            req.present_id,
            req.image_index,
            req.flags & HPRS_PRESENT_FLAGS_MASK,
            render_done_val,
            encode_done_val,
            req.guest_submit_ns,
        );
        Ok((
            Arc::clone(&self.present_ipc),
            msg,
            DirectPresentMeta {
                width,
                height,
                stride,
                timeline_sync_slot,
                present_id_sync_slot,
                encode_done_val,
                timeline_sem,
                host_submit_ns: monotonic_ns(),
                diag_label,
            },
        ))
    }

    pub(super) fn finish_direct_wsi_present(
        &mut self,
        req: &WsiPresentReq,
        meta: DirectPresentMeta,
        ack_opt: Option<helios_shm::layout::PresentAck>,
        wants_reply: bool,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let mut ack_pacing = (monotonic_ns(), 0u32, 60_000u32, 500u32, 0u32);
        let ack_ok = ack_opt.is_some_and(|ack| ack.status == PRESENT_ACK_STATUS_OK);
        if let Some(ack) = ack_opt {
            let now_ns = monotonic_ns();
            let complete_ns = if ack.encode_complete_ns != 0 {
                ack.encode_complete_ns
            } else {
                now_ns
            };
            let encode_us = compute_host_encode_us(meta.host_submit_ns, now_ns);
            ack_pacing = (
                complete_ns,
                ack.encoder_queue_depth,
                if ack.target_refresh_mhz != 0 {
                    ack.target_refresh_mhz
                } else {
                    60_000
                },
                encode_us,
                ack.reserved,
            );
            if ack.status == PRESENT_ACK_STATUS_FALLBACK_STAGING {
                if let Ok(sc) = self.swapchains.get_mut(req.swapchain_handle) {
                    sc.hprs_downgraded = true;
                    sc.mode = if !req.readback_buffer_handle.is_null() {
                        PresentMode::ReadbackShm
                    } else {
                        PresentMode::ReadbackStream
                    };
                }
            }
        }
        if should_host_signal_timeline_after_ack(ack_opt.map(|a| a.status)) {
            self.signal_timeline_semaphore_to_at_least(meta.timeline_sem, meta.encode_done_val);
        }

        if let Ok(sc) = self.swapchains.get_mut(req.swapchain_handle) {
            sc.last_completed_present_id = req.present_id;
        }
        // Mirror CL2 pacing telemetry immediately, but defer `timeline_sync_slot` +
        // `present_id_sync_slot` to `RetirePoller` when `infinigpu-host` accepted the slot
        // (`PRESENT_ACK_STATUS_OK`) so the guest only reuses the swapchain image AFTER GPU/NVENC
        // actually signals `encode_done_val` on `sc.timeline_sem` (`#106` Gap #2).
        if let Some(sb) = status_block {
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
        let deferred_to_poller = if ack_ok
            && self.supports_timeline_sem
            && self.shm_keepalive.is_some()
        {
            if let Some(ref poller) = self.retire_poller {
                let slot_writes = Self::build_wsi_slot_writes(
                    meta.timeline_sync_slot,
                    meta.encode_done_val,
                    meta.present_id_sync_slot,
                    req.present_id,
                );
                poller.enqueue_timeline_slots_with_label(
                    meta.timeline_sem,
                    meta.encode_done_val,
                    slot_writes,
                    Some(meta.diag_label),
                );
                true
            } else {
                false
            }
        } else {
            false
        };
        if !deferred_to_poller {
            if let Some(sb) = status_block {
                if (meta.timeline_sync_slot as usize) < SYNC_SLOT_COUNT {
                    sb.write_sync_slot(meta.timeline_sync_slot, meta.encode_done_val);
                }
                if (meta.present_id_sync_slot as usize) < SYNC_SLOT_COUNT {
                    sb.write_sync_slot(meta.present_id_sync_slot, req.present_id);
                }
            }
        }

        if wants_reply {
            let mut w = BinWriter::with_capacity(28);
            let resp = WsiPresentResp {
                vk_result: 0,
                width: meta.width,
                height: meta.height,
                stride: meta.stride,
                stream_pixels: Vec::new(),
                pixel_encoding: PIXEL_ENCODING_RAW,
                dirty_y_start: 0,
                dirty_y_end: meta.height,
                shm_payload_len: 0,
            };
            let _ = resp.encode(&mut w);
            DispatchOutcome::ok_reply(w.into_vec())
        } else {
            DispatchOutcome::none()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::compute_host_encode_us;

    #[test]
    fn compute_host_encode_us_measures_same_clock_duration_and_caps_at_100ms() {
        assert_eq!(compute_host_encode_us(1_000_000, 1_350_500), 350);
        assert_eq!(compute_host_encode_us(5_000_000, 4_000_000), 0);
        assert_eq!(compute_host_encode_us(0, 250_000_000), 100_000);
    }
}

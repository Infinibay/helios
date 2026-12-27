//! `vkQueueSubmit2` replay submission, command buffer ring recycling, and GPU timestamp accounting.

use super::*;

impl VmVkDevice {
    // -----------------------------------------------------------------------
    // QueueSubmit2 + Zero-Alloc HCMD Replay + DRR Timestamp Accounting
    // -----------------------------------------------------------------------

    pub(super) fn resolve_queue_key(&self, qfi: u32, qi: u32) -> (u32, u32) {
        if self.queues.contains_key(&(qfi, qi)) {
            (qfi, qi)
        } else if self.queues.contains_key(&(qfi, 0)) {
            (qfi, 0)
        } else {
            (self.primary_queue_family, 0)
        }
    }

    pub(super) fn resolve_queue_handle(&self, qfi: u32, qi: u32) -> vk::Queue {
        let key = self.resolve_queue_key(qfi, qi);
        self.queues[&key].queue
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn handle_queue_submit2(
        &mut self,
        req: QueueSubmit2Req,
        bulk_data: Option<&[u8]>,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
        pre_admitted_drr_ns: Option<u64>,
    ) -> DispatchOutcome {
        // H5: If caller already performed lock-free DRR admission/sleep outside `VmSession` mutex,
        // reuse `pre_admitted_drr_ns`; when solo on the host GPU, skip scheduler mutex & timestamps.
        let multi_vm_drr = self.scheduler.has_multiple_vms();
        let provisional_ns = match pre_admitted_drr_ns {
            Some(ns) => ns,
            None if multi_vm_drr => {
                let (decision, prov) = self.scheduler.admit_submission(&self.vm_id);
                if let AdmitDecision::Throttle(delay) = decision {
                    std::thread::sleep(delay);
                }
                prov
            }
            None => 0,
        };

        struct ReclaimedSlot {
            slot_idx: usize,
            cmd_buf: vk::CommandBuffer,
            retire_val: u64,
            queue_handle: vk::Queue,
            recycle_sem: vk::Semaphore,
            ts_pool: vk::QueryPool,
            ts_slot_busy: Arc<[AtomicBool; CMD_RING_SLOTS]>,
        }
        let qkey = self.resolve_queue_key(req.queue_family_index, req.queue_index);
        let reclaim_res: Result<ReclaimedSlot, vk::Result> = {
            let qs = self.queues.get_mut(&qkey).expect("primary queue exists");
            // Reclaim command buffer ring slot using internal timeline semaphore.
            let slot_idx = qs.next_slot % qs.cmd_ring.len();
            let (cb, prev_retire) = qs.cmd_ring[slot_idx];
            let mut wait_err: Option<vk::Result> = None;
            if prev_retire > 0 && self.supports_timeline_sem {
                // SAFETY: `qs.recycle_sem` belongs to `self.device`.
                match unsafe { self.device.get_semaphore_counter_value(qs.recycle_sem) } {
                    Ok(completed) if completed >= prev_retire => {}
                    Ok(_) => {
                        let wi = vk::SemaphoreWaitInfo::default()
                            .semaphores(std::slice::from_ref(&qs.recycle_sem))
                            .values(std::slice::from_ref(&prev_retire));
                        // SAFETY: `qs.recycle_sem` is a valid timeline semaphore.
                        match unsafe { self.device.wait_semaphores(&wi, 5_000_000_000) } {
                            Ok(()) => {}
                            Err(vk::Result::TIMEOUT) => {
                                // Retry once before aborting; NEVER reset an in-flight CB!
                                // SAFETY: `qs.recycle_sem` is a valid timeline semaphore.
                                if let Err(e2) =
                                    unsafe { self.device.wait_semaphores(&wi, 5_000_000_000) }
                                {
                                    wait_err = Some(e2);
                                }
                            }
                            Err(e) => {
                                wait_err = Some(e);
                            }
                        }
                    }
                    Err(e) => {
                        wait_err = Some(e);
                    }
                }
            }
            if let Some(e) = wait_err {
                Err(e)
            } else {
                // SAFETY: `cb` is retired and pool has `RESET_COMMAND_BUFFER`.
                if let Err(e) = unsafe {
                    self.device
                        .reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
                } {
                    Err(e)
                } else {
                    let rv = qs.next_retire_val;
                    qs.next_retire_val = qs.next_retire_val.wrapping_add(1).max(1);
                    qs.cmd_ring[slot_idx] = (cb, rv);
                    qs.next_slot = qs.next_slot.wrapping_add(1);
                    Ok(ReclaimedSlot {
                        slot_idx,
                        cmd_buf: cb,
                        retire_val: rv,
                        queue_handle: qs.queue,
                        recycle_sem: qs.recycle_sem,
                        ts_pool: qs.ts_query_pool,
                        ts_slot_busy: Arc::clone(&qs.ts_slot_busy),
                    })
                }
            }
        };

        let ReclaimedSlot {
            slot_idx,
            cmd_buf,
            retire_val,
            queue_handle,
            recycle_sem,
            ts_pool,
            ts_slot_busy,
        } = match reclaim_res {
            Ok(v) => v,
            Err(vk::Result::ERROR_DEVICE_LOST) => {
                let evt =
                    self.mark_device_lost(seq_id, queue_id, op::OP_VK_QUEUE_SUBMIT2, status_block);
                let mut out = if wants_reply {
                    DispatchOutcome::err_reply(
                        vk::Result::ERROR_DEVICE_LOST.as_raw(),
                        HeliosErrorCode::DeviceLost,
                        "cmd_ring reclaim DEVICE_LOST",
                    )
                } else {
                    DispatchOutcome::none()
                };
                out.async_event = Some(evt);
                return out;
            }
            Err(e) => {
                log::warn!(
                    "helios-host cmd_ring reclaim failed vm={} seq={}: {e:?}",
                    self.vm_id,
                    seq_id
                );
                if wants_reply {
                    return DispatchOutcome::err_reply(
                        e.as_raw(),
                        HeliosErrorCode::InternalError,
                        format!("cmd_ring reclaim failed: {e:?}"),
                    );
                }
                return DispatchOutcome::none();
            }
        };

        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cmd_buf` was just reset.
        if let Err(e) = unsafe { self.device.begin_command_buffer(cmd_buf, &begin_info) } {
            if let Some(qs) = self.queues.get_mut(&qkey) {
                qs.cmd_ring[slot_idx].1 = 0;
            }
            return self.sync_vk_result(
                Err(e),
                seq_id,
                queue_id,
                op::OP_VK_QUEUE_SUBMIT2,
                status_block,
            );
        }

        // H2: Per-slot timestamp query pair `[ts_base, ts_base + 1]` guarded by `ts_slot_busy` so
        // `cmd_reset_query_pool` NEVER races with `RetirePoller` reading results for the same slot.
        // Only record GPU timestamps when multiple VMs share the GPU (`multi_vm_drr`), avoiding
        // unnecessary `TOP_OF_PIPE`/`BOTTOM_OF_PIPE` pipeline bubbles on solo-VM gaming workloads.
        let ts_base = (slot_idx as u32) * 2;
        let record_ts = multi_vm_drr
            && ts_pool != vk::QueryPool::null()
            && self.supports_sync2
            && ts_slot_busy[slot_idx]
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok();
        if record_ts {
            // SAFETY: `ts_pool` has `2 * CMD_RING_SLOTS` timestamp queries and `ts_slot_busy[slot_idx]` is owned by us.
            unsafe {
                self.device
                    .cmd_reset_query_pool(cmd_buf, ts_pool, ts_base, 2);
                self.device.cmd_write_timestamp2(
                    cmd_buf,
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    ts_pool,
                    ts_base,
                );
            }
        }

        // Replay either bulk-arena HCMD stream or inline cmd_streams with zero per-command heap allocs,
        // propagating any malformed stream errors cleanly instead of silently submitting corrupted commands!
        let mut replay_err: Option<String> = None;
        if let Some(bulk_stream) = bulk_data {
            if let Err(e) = self.replay_hcmd_stream(cmd_buf, bulk_stream) {
                replay_err = Some(e);
            }
        }
        if replay_err.is_none() {
            for stream in &req.cmd_streams {
                if let Err(e) = self.replay_hcmd_stream(cmd_buf, stream) {
                    replay_err = Some(e);
                    break;
                }
            }
        }
        if let Some(msg) = replay_err {
            log::warn!(
                "helios-host HCMD replay failed vm={} seq={}: {msg}",
                self.vm_id,
                seq_id
            );
            if let Some(qs) = self.queues.get_mut(&qkey) {
                qs.cmd_ring[slot_idx].1 = 0;
            }
            if record_ts {
                ts_slot_busy[slot_idx].store(false, Ordering::Release);
            }
            // SAFETY: End/reset partially recorded command buffer before returning error.
            unsafe {
                let _ = self.device.end_command_buffer(cmd_buf);
            }
            if wants_reply {
                return DispatchOutcome::err_reply(
                    vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                    HeliosErrorCode::MalformedPayload,
                    format!("HCMD replay failed: {msg}"),
                );
            }
            return DispatchOutcome::none();
        }

        if record_ts {
            // SAFETY: `ts_pool` has `2 * CMD_RING_SLOTS` timestamp queries.
            unsafe {
                self.device.cmd_write_timestamp2(
                    cmd_buf,
                    vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                    ts_pool,
                    ts_base + 1,
                );
            }
        }

        // SAFETY: `cmd_buf` is recording.
        if let Err(e) = unsafe { self.device.end_command_buffer(cmd_buf) } {
            if let Some(qs) = self.queues.get_mut(&qkey) {
                qs.cmd_ring[slot_idx].1 = 0;
            }
            if record_ts {
                ts_slot_busy[slot_idx].store(false, Ordering::Release);
            }
            return self.sync_vk_result(
                Err(e),
                seq_id,
                queue_id,
                op::OP_VK_QUEUE_SUBMIT2,
                status_block,
            );
        }

        // Resolve optional fence + stamp monotonic fence_signal_epoch!
        let (vk_fence, fence_slot, fence_epoch) = if !req.fence_handle.is_null() {
            match self.fences.get_mut(req.fence_handle) {
                Ok(f) => {
                    f.pending_epoch = req.fence_signal_epoch;
                    (f.vk_fence, f.sync_slot_idx, req.fence_signal_epoch)
                }
                Err(_) => (vk::Fence::null(), None, 0),
            }
        } else {
            (vk::Fence::null(), None, 0)
        };

        // Resolve wait / signal semaphores into reusable ReplayScratch.
        self.scratch.wait_sem_infos.clear();
        for w in &req.wait_semaphores {
            if let Ok(s) = self.semaphores.get(w.semaphore_handle) {
                self.scratch.wait_sem_infos.push(
                    vk::SemaphoreSubmitInfo::default()
                        .semaphore(s.vk_semaphore)
                        .value(w.value)
                        .stage_mask(vk::PipelineStageFlags2::from_raw(w.stage_mask)),
                );
            }
        }
        self.scratch.signal_sem_infos.clear();
        let mut timeline_updates: Vec<(u16, u64)> = Vec::new();
        for s_req in &req.signal_semaphores {
            if let Ok(s) = self.semaphores.get(s_req.semaphore_handle) {
                self.scratch.signal_sem_infos.push(
                    vk::SemaphoreSubmitInfo::default()
                        .semaphore(s.vk_semaphore)
                        .value(s_req.value)
                        .stage_mask(vk::PipelineStageFlags2::from_raw(s_req.stage_mask)),
                );
                if s.is_timeline {
                    if let Some(slot) = s.sync_slot_idx {
                        timeline_updates.push((slot, s_req.value));
                    }
                }
            }
        }
        if self.supports_timeline_sem {
            self.scratch.signal_sem_infos.push(
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(recycle_sem)
                    .value(retire_val)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
            );
        }

        let submit_res = if self.supports_sync2 {
            let cb_info = vk::CommandBufferSubmitInfo::default().command_buffer(cmd_buf);
            let submit_info = vk::SubmitInfo2::default()
                .wait_semaphore_infos(&self.scratch.wait_sem_infos)
                .command_buffer_infos(std::slice::from_ref(&cb_info))
                .signal_semaphore_infos(&self.scratch.signal_sem_infos);
            // SAFETY: All handles belong to `self.device` and structs stay live for `queue_submit2`.
            unsafe {
                self.device
                    .queue_submit2(queue_handle, &[submit_info], vk_fence)
            }
        } else {
            // Legacy Vulkan 1.1/1.2 fallback: preserve wait/signal semaphores, wait stages,
            // and timeline semaphore values (including `recycle_sem`)!
            let wait_sems: Vec<vk::Semaphore> = self
                .scratch
                .wait_sem_infos
                .iter()
                .map(|w| w.semaphore)
                .collect();
            let wait_stages: Vec<vk::PipelineStageFlags> = self
                .scratch
                .wait_sem_infos
                .iter()
                .map(|w| {
                    let s1 = stage2_bits_to_stage1(w.stage_mask);
                    if s1.is_empty() {
                        vk::PipelineStageFlags::ALL_COMMANDS
                    } else {
                        s1
                    }
                })
                .collect();
            let wait_vals: Vec<u64> = self
                .scratch
                .wait_sem_infos
                .iter()
                .map(|w| w.value)
                .collect();
            let sig_sems: Vec<vk::Semaphore> = self
                .scratch
                .signal_sem_infos
                .iter()
                .map(|s| s.semaphore)
                .collect();
            let sig_vals: Vec<u64> = self
                .scratch
                .signal_sem_infos
                .iter()
                .map(|s| s.value)
                .collect();
            let mut tl_info = vk::TimelineSemaphoreSubmitInfo::default()
                .wait_semaphore_values(&wait_vals)
                .signal_semaphore_values(&sig_vals);
            let mut submit_info = vk::SubmitInfo::default()
                .wait_semaphores(&wait_sems)
                .wait_dst_stage_mask(&wait_stages)
                .command_buffers(std::slice::from_ref(&cmd_buf))
                .signal_semaphores(&sig_sems);
            if self.supports_timeline_sem {
                submit_info = submit_info.push_next(&mut tl_info);
            }
            // SAFETY: All handles and slices belong to `self.device` and live through `queue_submit`.
            unsafe {
                self.device
                    .queue_submit(queue_handle, &[submit_info], vk_fence)
            }
        };

        if !req.wait_semaphores.is_empty() || !req.signal_semaphores.is_empty() {
            if let Some(ref poller) = self.retire_poller {
                let ws: Vec<(u64, u64)> = req
                    .wait_semaphores
                    .iter()
                    .map(|w| (w.semaphore_handle.raw(), w.value))
                    .collect();
                let ss: Vec<(u64, u64)> = req
                    .signal_semaphores
                    .iter()
                    .map(|s| (s.semaphore_handle.raw(), s.value))
                    .collect();
                poller.record_sync_op(format!(
                    "SUBMIT seq={} q={:?} cbs={} w={:?} s={:?} fence={:?} res={:?}",
                    seq_id,
                    qkey,
                    req.cmd_streams.len(),
                    ws,
                    ss,
                    req.fence_handle,
                    submit_res
                ));
            }
        }

        if let Err(e) = submit_res {
            log::warn!(
                "helios-host queue_submit2 failed vm={} seq={}: {e:?}",
                self.vm_id,
                seq_id
            );
            if let Some(qs) = self.queues.get_mut(&qkey) {
                qs.cmd_ring[slot_idx].1 = 0;
            }
            if record_ts {
                ts_slot_busy[slot_idx].store(false, Ordering::Release);
            }
            if e == vk::Result::ERROR_DEVICE_LOST {
                let evt =
                    self.mark_device_lost(seq_id, queue_id, op::OP_VK_QUEUE_SUBMIT2, status_block);
                let mut out = if wants_reply {
                    DispatchOutcome::err_reply(
                        e.as_raw(),
                        HeliosErrorCode::DeviceLost,
                        "vkQueueSubmit2 DEVICE_LOST",
                    )
                } else {
                    DispatchOutcome::none()
                };
                out.async_event = Some(evt);
                return out;
            }
            if wants_reply {
                return DispatchOutcome::err_reply(
                    e.as_raw(),
                    HeliosErrorCode::InternalError,
                    format!("vkQueueSubmit2 failed: {e:?}"),
                );
            }
            return DispatchOutcome::none();
        }

        // H2: Check non-blocking `get_semaphore_counter_value` (~100 ns) first for already-completed
        // jobs; otherwise hand off immediately to async `RetirePoller` with ZERO blocking wait inside
        // `dev_mutex` so sibling queues (pipeline compile, descriptors, WSI present) never stall!
        let mut ts_handed_off = false;
        if (fence_slot.is_some() || !timeline_updates.is_empty() || record_ts)
            && self.supports_timeline_sem
        {
            // SAFETY: `recycle_sem` is a valid timeline semaphore on `self.device`.
            let completed_now = unsafe { self.device.get_semaphore_counter_value(recycle_sem) }
                .is_ok_and(|cur| cur >= retire_val);
            let done_inline = if completed_now {
                true
            } else if self.retire_poller.is_some() {
                false
            } else {
                let wi = vk::SemaphoreWaitInfo::default()
                    .semaphores(std::slice::from_ref(&recycle_sem))
                    .values(std::slice::from_ref(&retire_val));
                // SAFETY: `recycle_sem` is a valid timeline semaphore on `self.device`.
                unsafe { self.device.wait_semaphores(&wi, 50_000) }.is_ok()
            };
            if done_inline {
                if let Some(sb) = status_block {
                    if let Some(slot) = fence_slot {
                        sb.write_sync_slot(slot, fence_epoch);
                    }
                    for &(slot, val) in &timeline_updates {
                        sb.write_sync_slot(slot, val);
                    }
                }
                if record_ts {
                    let mut ticks = [0u64; 2];
                    // SAFETY: `ts_pool` completed via `recycle_sem` and owns `[ts_base..ts_base+2]`.
                    if unsafe {
                        self.device.get_query_pool_results(
                            ts_pool,
                            ts_base,
                            &mut ticks,
                            vk::QueryResultFlags::TYPE_64,
                        )
                    }
                    .is_ok()
                    {
                        let delta = ticks[1].saturating_sub(ticks[0]);
                        let gpu_ns = (delta as f64 * self.caps.timestamp_period as f64) as u64;
                        self.scheduler
                            .record_gpu_time(&self.vm_id, provisional_ns, gpu_ns);
                    }
                    ts_slot_busy[slot_idx].store(false, Ordering::Release);
                }
            } else if let Some(ref poller) = self.retire_poller {
                ts_handed_off = record_ts;
                poller.enqueue(PendingRetire {
                    recycle_sem,
                    retire_val,
                    fence_slot: fence_slot.map(|s| (s, fence_epoch)),
                    timeline_updates,
                    ts_query: record_ts.then_some((
                        ts_pool,
                        ts_base,
                        Arc::clone(&ts_slot_busy),
                        slot_idx,
                    )),
                    provisional_ns,
                });
            }
        }
        if record_ts
            && !ts_handed_off
            && (!self.supports_timeline_sem || self.retire_poller.is_none())
        {
            ts_slot_busy[slot_idx].store(false, Ordering::Release);
        }

        self.ok_if_sync(wants_reply)
    }

    /// Attaches the owning `VmSession`'s shared WSI sync-slot & surface-ID pool so concurrent
    /// guest processes never collide on `HostStatusBlock::sync_slots[384..480]`.
    pub fn set_wsi_pool(&mut self, pool: Arc<Mutex<WsiSyncSlotPool>>) {
        self.wsi_pool = pool;
    }
}

//! Lock-releasing `Mutex<VmVkDevice>` dispatcher for blocking waits, pipeline compiles, and direct WSI present.

use super::*;

impl VmVkDevice {
    /// Dispatches a packet against a per-device `Mutex<VmVkDevice>`, automatically releasing
    /// `dev_mutex` across blocking GPU waits (`vkWaitForFences`, `vkWaitSemaphores`,
    /// `vkQueueWaitIdle`, `vkDeviceWaitIdle`), blocking present IPC (`PresentIpcClient::send_present_slot`),
    /// and pipeline compilation (`vkCreateGraphicsPipelines`, `vkCreateComputePipelines`) so
    /// sibling queues on the same `VkDevice` NEVER deadlock or stall!
    ///
    /// Caller MUST hold `OwnedVmDevice.alive.read()` (plus `sync_destroy_lock.read()` for wait
    /// ops and `pipeline_dep_lock.read()` for pipeline creation) for the duration of this call.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_with_mutex(
        dev_mutex: &Mutex<VmVkDevice>,
        opcode: u16,
        flags: u16,
        seq_id: u64,
        queue_id: u16,
        payload: &[u8],
        bulk_data: Option<&[u8]>,
        status_block: Option<StatusBlockRef<'_>>,
        pre_admitted_drr_ns: Option<u64>,
    ) -> DispatchOutcome {
        let wants_reply = (flags & FLAG_SYNC_REPLY) != 0;
        match opcode {
            op::OP_VK_WAIT_FOR_FENCES => {
                let mut r = BinReader::new(payload);
                let Ok(req) = WaitForFencesReq::decode(&mut r) else {
                    return dev_mutex.lock().malformed(true);
                };
                let (vk_dev, vk_fences, handles_used) = {
                    let dev = dev_mutex.lock();
                    if dev.device_lost {
                        return dev.device_lost_outcome(true);
                    }
                    let mut vk_fences = Vec::with_capacity(req.fences.len());
                    let mut handles_used = Vec::with_capacity(req.fences.len());
                    for h in &req.fences {
                        if let Ok(f) = dev.fences.get(*h) {
                            vk_fences.push(f.vk_fence);
                            handles_used.push(*h);
                        }
                    }
                    (Arc::clone(&dev.device), vk_fences, handles_used)
                };
                let res = if vk_fences.is_empty() {
                    Ok(())
                } else {
                    // SAFETY: All fences belong to `vk_dev` and caller holds `sync_destroy_lock.read()`.
                    unsafe { vk_dev.wait_for_fences(&vk_fences, req.wait_all, req.timeout_ns) }
                };
                if res.is_ok() {
                    if let Some(sb) = status_block {
                        let dev = dev_mutex.lock();
                        for h in handles_used {
                            if let Ok(f) = dev.fences.get(h) {
                                if let Some(slot) = f.sync_slot_idx {
                                    // SAFETY: `f.vk_fence` belongs to `dev.device`.
                                    if unsafe { dev.device.get_fence_status(f.vk_fence) }
                                        .unwrap_or(false)
                                    {
                                        sb.write_sync_slot(slot, f.pending_epoch);
                                    }
                                }
                            }
                        }
                    }
                }
                let vk_code = match res {
                    Ok(()) => vk::Result::SUCCESS.as_raw(),
                    Err(e) => e.as_raw(),
                };
                let mut w = BinWriter::new();
                VkResultResp { vk_result: vk_code }.encode(&mut w);
                DispatchOutcome::ok_reply(w.into_vec())
            }
            op::OP_VK_WAIT_SEMAPHORES => {
                let mut r = BinReader::new(payload);
                let Ok(req) = WaitSemaphoresReq::decode(&mut r) else {
                    return dev_mutex.lock().malformed(true);
                };
                let (vk_dev, vk_sems, vals, handles) = {
                    let dev = dev_mutex.lock();
                    if dev.device_lost {
                        return dev.device_lost_outcome(true);
                    }
                    if !dev.supports_timeline_sem {
                        let mut w = BinWriter::new();
                        VkResultResp {
                            vk_result: vk::Result::ERROR_FEATURE_NOT_PRESENT.as_raw(),
                        }
                        .encode(&mut w);
                        return DispatchOutcome::ok_reply(w.into_vec());
                    }
                    if req.semaphores.len() != req.values.len() {
                        return dev.malformed(true);
                    }
                    let mut vk_sems = Vec::with_capacity(req.semaphores.len());
                    let mut vals = Vec::with_capacity(req.values.len());
                    let mut handles = Vec::with_capacity(req.semaphores.len());
                    for (&sh, &v) in req.semaphores.iter().zip(req.values.iter()) {
                        let Ok(sem) = dev.semaphores.get(sh) else {
                            continue;
                        };
                        if !sem.is_timeline {
                            return DispatchOutcome::err_reply(
                                vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                                HeliosErrorCode::InvalidHandle,
                                "WaitSemaphores requires timeline semaphores",
                            );
                        }
                        vk_sems.push(sem.vk_semaphore);
                        vals.push(v);
                        handles.push(sh);
                    }
                    (Arc::clone(&dev.device), vk_sems, vals, handles)
                };
                let res = if vk_sems.is_empty() {
                    Ok(())
                } else {
                    let wi = vk::SemaphoreWaitInfo::default()
                        .flags(vk::SemaphoreWaitFlags::from_raw(req.flags))
                        .semaphores(&vk_sems)
                        .values(&vals);
                    // SAFETY: All timeline semaphores belong to `vk_dev` and caller holds `sync_destroy_lock.read()`.
                    unsafe { vk_dev.wait_semaphores(&wi, req.timeout_ns) }
                };
                if let Some(sb) = status_block {
                    let dev = dev_mutex.lock();
                    for sh in handles {
                        if let Ok(sem) = dev.semaphores.get(sh) {
                            if let Some(slot) = sem.sync_slot_idx {
                                // SAFETY: `sem.vk_semaphore` belongs to `dev.device`.
                                if let Ok(cur) = unsafe {
                                    dev.device.get_semaphore_counter_value(sem.vk_semaphore)
                                } {
                                    sb.write_sync_slot(slot, cur);
                                }
                            }
                        }
                    }
                }
                let mut w = BinWriter::new();
                VkResultResp {
                    vk_result: res.err().map_or(0, |e| e.as_raw()),
                }
                .encode(&mut w);
                DispatchOutcome::ok_reply(w.into_vec())
            }
            op::OP_VK_QUEUE_WAIT_IDLE => {
                let mut r = BinReader::new(payload);
                // Submit a zero-work timeline signal on the target queue under `dev_mutex`, then
                // drop `dev_mutex` and wait on the thread-safe timeline semaphore! This guarantees
                // both Vulkan external-sync compliance on VkQueue AND zero deadlock with other queues.
                let wait_target = {
                    let mut dev = dev_mutex.lock();
                    if dev.device_lost {
                        return dev.device_lost_outcome(true);
                    }
                    let qfi = r.read_u32().unwrap_or(dev.primary_queue_family);
                    let qi = r.read_u32().unwrap_or(0);
                    let qkey = dev.resolve_queue_key(qfi, qi);
                    if dev.supports_timeline_sem {
                        let qs = dev.queues.get_mut(&qkey).expect("queue exists");
                        let q = qs.queue;
                        let sem = qs.recycle_sem;
                        let rv = qs.next_retire_val;
                        qs.next_retire_val = qs.next_retire_val.wrapping_add(1).max(1);
                        let submit_res = if dev.supports_sync2 {
                            let sig = vk::SemaphoreSubmitInfo::default()
                                .semaphore(sem)
                                .value(rv)
                                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
                            let si = vk::SubmitInfo2::default()
                                .signal_semaphore_infos(std::slice::from_ref(&sig));
                            // SAFETY: `q` and `sem` belong to `dev.device`.
                            unsafe { dev.device.queue_submit2(q, &[si], vk::Fence::null()) }
                        } else {
                            let mut tl = vk::TimelineSemaphoreSubmitInfo::default()
                                .signal_semaphore_values(std::slice::from_ref(&rv));
                            let si = vk::SubmitInfo::default()
                                .signal_semaphores(std::slice::from_ref(&sem))
                                .push_next(&mut tl);
                            // SAFETY: `q` and `sem` belong to `dev.device`.
                            unsafe { dev.device.queue_submit(q, &[si], vk::Fence::null()) }
                        };
                        match submit_res {
                            Ok(()) => Some((Arc::clone(&dev.device), sem, rv)),
                            Err(e) => {
                                return dev.sync_vk_result(
                                    Err(e),
                                    seq_id,
                                    queue_id,
                                    opcode,
                                    status_block,
                                );
                            }
                        }
                    } else {
                        // Legacy non-timeline fallback: execute directly under lock.
                        let q = dev.queues[&qkey].queue;
                        // SAFETY: `q` belongs to `dev.device`.
                        let res = unsafe { dev.device.queue_wait_idle(q) };
                        return dev.sync_vk_result(res, seq_id, queue_id, opcode, status_block);
                    }
                };
                if let Some((vk_dev, sem, rv)) = wait_target {
                    let wi = vk::SemaphoreWaitInfo::default()
                        .semaphores(std::slice::from_ref(&sem))
                        .values(std::slice::from_ref(&rv));
                    // SAFETY: `sem` belongs to `vk_dev` and caller holds `alive.read()`.
                    let res = unsafe { vk_dev.wait_semaphores(&wi, u64::MAX) };
                    let mut dev = dev_mutex.lock();
                    if res.is_ok() {
                        if let Some(sb) = status_block {
                            for sem in dev.semaphores.values() {
                                if sem.is_timeline {
                                    if let Some(slot) = sem.sync_slot_idx {
                                        // SAFETY: `sem.vk_semaphore` belongs to `dev.device`.
                                        if let Ok(cur) = unsafe {
                                            dev.device.get_semaphore_counter_value(sem.vk_semaphore)
                                        } {
                                            sb.write_sync_slot(slot, cur);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    return dev.sync_vk_result(res, seq_id, queue_id, opcode, status_block);
                }
                DispatchOutcome::none()
            }
            op::OP_VK_DEVICE_WAIT_IDLE => {
                // Signal every queue's timeline semaphore under `dev_mutex`, then wait unlocked!
                let wait_targets = {
                    let mut dev = dev_mutex.lock();
                    if dev.device_lost {
                        return dev.device_lost_outcome(true);
                    }
                    if dev.supports_timeline_sem && !dev.queues.is_empty() {
                        let supports_sync2 = dev.supports_sync2;
                        let vk_dev = Arc::clone(&dev.device);
                        let mut sems = Vec::with_capacity(dev.queues.len());
                        let mut vals = Vec::with_capacity(dev.queues.len());
                        let mut submit_err: Option<vk::Result> = None;
                        for qs in dev.queues.values_mut() {
                            let q = qs.queue;
                            let sem = qs.recycle_sem;
                            let rv = qs.next_retire_val;
                            qs.next_retire_val = qs.next_retire_val.wrapping_add(1).max(1);
                            let res = if supports_sync2 {
                                let sig = vk::SemaphoreSubmitInfo::default()
                                    .semaphore(sem)
                                    .value(rv)
                                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
                                let si = vk::SubmitInfo2::default()
                                    .signal_semaphore_infos(std::slice::from_ref(&sig));
                                // SAFETY: `q` and `sem` belong to `vk_dev`.
                                unsafe { vk_dev.queue_submit2(q, &[si], vk::Fence::null()) }
                            } else {
                                let mut tl = vk::TimelineSemaphoreSubmitInfo::default()
                                    .signal_semaphore_values(std::slice::from_ref(&rv));
                                let si = vk::SubmitInfo::default()
                                    .signal_semaphores(std::slice::from_ref(&sem))
                                    .push_next(&mut tl);
                                // SAFETY: `q` and `sem` belong to `vk_dev`.
                                unsafe { vk_dev.queue_submit(q, &[si], vk::Fence::null()) }
                            };
                            if let Err(e) = res {
                                submit_err = Some(e);
                                break;
                            }
                            sems.push(sem);
                            vals.push(rv);
                        }
                        if let Some(e) = submit_err {
                            return dev.sync_vk_result(
                                Err(e),
                                seq_id,
                                queue_id,
                                opcode,
                                status_block,
                            );
                        }
                        Some((vk_dev, sems, vals))
                    } else {
                        // SAFETY: `dev.device` is valid.
                        let res = unsafe { dev.device.device_wait_idle() };
                        return dev.sync_vk_result(res, seq_id, queue_id, opcode, status_block);
                    }
                };
                if let Some((vk_dev, sems, vals)) = wait_targets {
                    let wi = vk::SemaphoreWaitInfo::default()
                        .semaphores(&sems)
                        .values(&vals);
                    // SAFETY: All `sems` belong to `vk_dev` and caller holds `alive.read()`.
                    let res = unsafe { vk_dev.wait_semaphores(&wi, u64::MAX) };
                    let mut dev = dev_mutex.lock();
                    if res.is_ok() {
                        if let Some(sb) = status_block {
                            for sem in dev.semaphores.values() {
                                if sem.is_timeline {
                                    if let Some(slot) = sem.sync_slot_idx {
                                        // SAFETY: `sem.vk_semaphore` belongs to `dev.device`.
                                        if let Ok(cur) = unsafe {
                                            dev.device.get_semaphore_counter_value(sem.vk_semaphore)
                                        } {
                                            sb.write_sync_slot(slot, cur);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    return dev.sync_vk_result(res, seq_id, queue_id, opcode, status_block);
                }
                DispatchOutcome::none()
            }
            op::OP_WSI_PRESENT => {
                use helios_proto::present::{
                    PRESENT_FLAG_DEMOTE_DESKTOP, WSI_PRESENT_FLAG_ASYNC_READBACK,
                };
                let mut r = BinReader::new(payload);
                let Ok(req) = WsiPresentReq::decode(&mut r) else {
                    return dev_mutex.lock().malformed(wants_reply);
                };

                // If a `Hybrid` swapchain just demoted `DirectZeroCopy -> ReadbackShm`, notify
                // `infinigpu-host` with `PRESENT_FLAG_DEMOTE_DESKTOP` OUTSIDE `dev_mutex` so it
                // releases the HPRS desktop override immediately (`#106` Gap #7 / `#118`).
                let demote_notify = {
                    let dev = dev_mutex.lock();
                    if dev.device_lost {
                        return dev.device_lost_outcome(wants_reply);
                    }
                    if req.mode != PresentMode::DirectZeroCopy
                        && (req.flags & PRESENT_FLAG_DEMOTE_DESKTOP) != 0
                        && dev.present_ipc.is_connected()
                    {
                        dev.swapchains
                            .get(req.swapchain_handle)
                            .ok()
                            .filter(|sc| sc.direct_present_capable)
                            .map(|sc| {
                                (
                                    Arc::clone(&dev.present_ipc),
                                    crate::present::hash_vm_id(&dev.vm_id),
                                    sc.surface_id,
                                )
                            })
                    } else {
                        None
                    }
                };
                if let Some((ipc, vm_hash, sid)) = demote_notify {
                    ipc.notify_demote_desktop(vm_hash, sid, req.present_id);
                }

                // Classify present execution mode under `dev_mutex`, releasing `dev_mutex` across
                // BOTH HPRS `send_present_slot` IPC AND sync `ReadbackShm` GPU/DMA waits!
                enum PresentStage {
                    DirectIpc(
                        Arc<PresentIpcClient>,
                        helios_shm::layout::PresentSlot,
                        present_submit::DirectPresentMeta,
                    ),
                    SyncReadbackShm(
                        Arc<ash::Device>,
                        vk::Semaphore,
                        u64,
                        present_readback::SyncReadbackMeta,
                    ),
                    Done(DispatchOutcome),
                }

                let stage = {
                    let mut dev = dev_mutex.lock();
                    if dev.device_lost {
                        return dev.device_lost_outcome(wants_reply);
                    }
                    let eff_mode = dev.swapchains.get(req.swapchain_handle).ok().map(|sc| {
                        (
                            sc.direct_present_capable,
                            sc.effective_present_mode(req.mode),
                        )
                    });
                    match eff_mode {
                        Some((true, PresentMode::DirectZeroCopy))
                            if dev.present_ipc.is_connected() =>
                        {
                            match dev.prepare_direct_wsi_present(&req) {
                                Ok((ipc, msg, meta)) => PresentStage::DirectIpc(ipc, msg, meta),
                                Err(early) => PresentStage::Done(early),
                            }
                        }
                        Some((_, PresentMode::ReadbackShm))
                            if !wants_reply
                                && (req.flags & WSI_PRESENT_FLAG_ASYNC_READBACK) != 0
                                && dev.supports_timeline_sem
                                && dev.shm_keepalive.is_some()
                                && dev.retire_poller.is_some() =>
                        {
                            PresentStage::Done(dev.handle_async_readback_shm_present(
                                &req,
                                seq_id,
                                queue_id,
                                status_block,
                            ))
                        }
                        Some((_, PresentMode::ReadbackShm)) if dev.supports_timeline_sem => {
                            match dev.prepare_sync_readback_shm(
                                &req,
                                seq_id,
                                queue_id,
                                status_block,
                            ) {
                                Ok((vk_dev, sem, rv, meta)) => {
                                    PresentStage::SyncReadbackShm(vk_dev, sem, rv, meta)
                                }
                                Err(early) => PresentStage::Done(early),
                            }
                        }
                        _ => {
                            return dev.handle_wsi_present(
                                req,
                                wants_reply,
                                seq_id,
                                queue_id,
                                status_block,
                            );
                        }
                    }
                };

                match stage {
                    PresentStage::Done(out) => out,
                    PresentStage::DirectIpc(ipc_client, msg, meta) => {
                        // Blocking Unix socket send/recv runs OUTSIDE `dev_mutex`!
                        let ack_opt = ipc_client.send_present_slot(&msg).ok().flatten();
                        let mut dev = dev_mutex.lock();
                        dev.finish_direct_wsi_present(
                            &req,
                            meta,
                            ack_opt,
                            wants_reply,
                            status_block,
                        )
                    }
                    PresentStage::SyncReadbackShm(vk_dev, recycle_sem, rv, meta) => {
                        // Blocking GPU/DMA timeline wait runs OUTSIDE `dev_mutex` so sibling
                        // queues submit & compile concurrently! (`recycle_sem` stays alive under
                        // caller's `OwnedVmDevice.alive.read()` guard.)
                        let wi = vk::SemaphoreWaitInfo::default()
                            .semaphores(std::slice::from_ref(&recycle_sem))
                            .values(std::slice::from_ref(&rv));
                        // SAFETY: `recycle_sem` belongs to `vk_dev` and stays alive under `alive.read()`.
                        let wait_res = match unsafe { vk_dev.wait_semaphores(&wi, 5_000_000_000) } {
                            Ok(()) => Ok(()),
                            Err(vk::Result::TIMEOUT) => unsafe {
                                vk_dev.wait_semaphores(&wi, 5_000_000_000)
                            },
                            Err(e) => Err(e),
                        };
                        let mut dev = dev_mutex.lock();
                        dev.finish_sync_readback_shm(
                            &req,
                            meta,
                            wait_res,
                            seq_id,
                            queue_id,
                            status_block,
                        )
                    }
                }
            }
            op::OP_VK_CREATE_COMPUTE_PIPELINES => {
                let mut r = BinReader::new(payload);
                let Ok(req) = CreateComputePipelinesReq::decode(&mut r) else {
                    return dev_mutex.lock().malformed(wants_reply);
                };
                Self::handle_create_compute_pipelines_with_mutex(
                    dev_mutex,
                    req,
                    wants_reply,
                    seq_id,
                    queue_id,
                    status_block,
                )
            }
            op::OP_VK_CREATE_GRAPHICS_PIPELINES => {
                let mut r = BinReader::new(payload);
                let Ok(req) = CreateGraphicsPipelinesReq::decode(&mut r) else {
                    return dev_mutex.lock().malformed(wants_reply);
                };
                Self::handle_create_graphics_pipelines_with_mutex(
                    dev_mutex,
                    req,
                    wants_reply,
                    seq_id,
                    queue_id,
                    status_block,
                )
            }
            op::OP_VK_CREATE_RT_PIPELINES => {
                let mut r = BinReader::new(payload);
                let Ok(req) = helios_proto::vulkan::CreateRayTracingPipelinesReq::decode(&mut r)
                else {
                    return dev_mutex.lock().malformed(wants_reply);
                };
                Self::handle_create_rt_pipelines_with_mutex(
                    dev_mutex,
                    req,
                    wants_reply,
                    seq_id,
                    queue_id,
                    status_block,
                )
            }
            _ => dev_mutex.lock().dispatch_packet_with_drr(
                opcode,
                flags,
                seq_id,
                queue_id,
                payload,
                bulk_data,
                status_block,
                pre_admitted_drr_ns,
            ),
        }
    }
}

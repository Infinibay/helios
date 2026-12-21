//! Fences, binary/timeline semaphores, and Vulkan events.

use super::*;
use helios_proto::vulkan::GetSemaphoreCounterResp;

impl VmVkDevice {
    // -----------------------------------------------------------------------
    // Sync Objects (Monotonic `fence_epoch: u64` + Timeline Semaphores)
    // -----------------------------------------------------------------------

    pub(super) fn handle_create_fence(
        &mut self,
        req: CreateFenceReq,
        wants_reply: bool,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let mut fci = vk::FenceCreateInfo::default();
        if req.signaled {
            fci = fci.flags(vk::FenceCreateFlags::SIGNALED);
        }
        // SAFETY: `fci` is valid.
        match unsafe { self.device.create_fence(&fci, None) } {
            Ok(vk_fence) => {
                let sync_slot_idx =
                    ((req.sync_slot_idx as usize) < SYNC_SLOT_COUNT).then_some(req.sync_slot_idx);
                if let Err(e) = self.fences.insert(
                    req.fence_handle,
                    FenceEntry {
                        vk_fence,
                        sync_slot_idx,
                        pending_epoch: u64::from(req.signaled),
                    },
                ) {
                    // SAFETY: Clean up fence on slab insert failure (M2).
                    unsafe {
                        self.device.destroy_fence(vk_fence, None);
                    }
                    if wants_reply {
                        return DispatchOutcome::err_reply(
                            e.vk_result(),
                            HeliosErrorCode::InvalidHandle,
                            format!("CreateFence slab insert failed: {e:?}"),
                        );
                    }
                    return DispatchOutcome::none();
                }
                if let (Some(slot), Some(sb)) = (sync_slot_idx, status_block) {
                    sb.reset_sync_slot(slot, u64::from(req.signaled));
                }
                self.ok_if_sync(wants_reply)
            }
            Err(e) => {
                let _ = self.fences.insert_poisoned(req.fence_handle, e.as_raw());
                if wants_reply {
                    DispatchOutcome::err_reply(
                        e.as_raw(),
                        HeliosErrorCode::InternalError,
                        format!("vkCreateFence failed: {e:?}"),
                    )
                } else {
                    DispatchOutcome::none()
                }
            }
        }
    }

    pub(super) fn handle_reset_fences(
        &mut self,
        req: ResetFencesReq,
        wants_reply: bool,
    ) -> DispatchOutcome {
        let mut vk_fences = Vec::with_capacity(req.fences.len());
        for h in req.fences {
            if let Ok(f) = self.fences.get(h) {
                vk_fences.push(f.vk_fence);
            }
        }
        if !vk_fences.is_empty() {
            // SAFETY: All fences belong to `self.device`.
            let _ = unsafe { self.device.reset_fences(&vk_fences) };
        }
        self.ok_if_sync(wants_reply)
    }

    pub(super) fn handle_wait_for_fences(
        &mut self,
        req: WaitForFencesReq,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let mut vk_fences = Vec::with_capacity(req.fences.len());
        let mut handles_used = Vec::with_capacity(req.fences.len());
        for h in &req.fences {
            if let Ok(f) = self.fences.get(*h) {
                vk_fences.push(f.vk_fence);
                handles_used.push(*h);
            }
        }
        let res = if vk_fences.is_empty() {
            Ok(())
        } else {
            // SAFETY: All fences belong to `self.device`.
            unsafe {
                self.device
                    .wait_for_fences(&vk_fences, req.wait_all, req.timeout_ns)
            }
        };
        if res.is_ok() {
            // Mirror signaled monotonic fence_epoch into HostStatusBlock.sync_slots!
            if let Some(sb) = status_block {
                for h in handles_used {
                    if let Ok(f) = self.fences.get(h) {
                        if let Some(slot) = f.sync_slot_idx {
                            // SAFETY: `f.vk_fence` belongs to `self.device`.
                            if unsafe { self.device.get_fence_status(f.vk_fence) }.unwrap_or(false)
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

    pub(super) fn handle_get_fence_status(
        &self,
        handle: HeliosHandle,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let Ok(f) = self.fences.get(handle) else {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                HeliosErrorCode::InvalidHandle,
                "unknown fence handle",
            );
        };
        // SAFETY: `f.vk_fence` belongs to `self.device`.
        let signaled = unsafe { self.device.get_fence_status(f.vk_fence) };
        let vk_res = match signaled {
            Ok(true) => {
                if let (Some(slot), Some(sb)) = (f.sync_slot_idx, status_block) {
                    sb.write_sync_slot(slot, f.pending_epoch);
                }
                vk::Result::SUCCESS.as_raw()
            }
            Ok(false) => vk::Result::NOT_READY.as_raw(),
            Err(e) => e.as_raw(),
        };
        let mut w = BinWriter::new();
        VkResultResp { vk_result: vk_res }.encode(&mut w);
        DispatchOutcome::ok_reply(w.into_vec())
    }

    pub(super) fn handle_create_semaphore(
        &mut self,
        req: CreateSemaphoreReq,
        wants_reply: bool,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let mut type_ci = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(req.initial_value);
        let mut sci = vk::SemaphoreCreateInfo::default();
        if req.is_timeline && self.supports_timeline_sem {
            sci = sci.push_next(&mut type_ci);
        }
        // SAFETY: `sci` references valid stack data.
        match unsafe { self.device.create_semaphore(&sci, None) } {
            Ok(vk_semaphore) => {
                let sync_slot_idx =
                    ((req.sync_slot_idx as usize) < SYNC_SLOT_COUNT).then_some(req.sync_slot_idx);
                if let Err(e) = self.semaphores.insert(
                    req.semaphore_handle,
                    SemaphoreEntry {
                        vk_semaphore,
                        is_timeline: req.is_timeline,
                        sync_slot_idx,
                    },
                ) {
                    // SAFETY: Clean up semaphore on slab insert failure (M2).
                    unsafe {
                        self.device.destroy_semaphore(vk_semaphore, None);
                    }
                    if wants_reply {
                        return DispatchOutcome::err_reply(
                            e.vk_result(),
                            HeliosErrorCode::InvalidHandle,
                            format!("CreateSemaphore slab insert failed: {e:?}"),
                        );
                    }
                    return DispatchOutcome::none();
                }
                if req.is_timeline {
                    if let (Some(slot), Some(sb)) = (sync_slot_idx, status_block) {
                        sb.reset_sync_slot(slot, req.initial_value);
                    }
                }
                self.ok_if_sync(wants_reply)
            }
            Err(e) => {
                let _ = self
                    .semaphores
                    .insert_poisoned(req.semaphore_handle, e.as_raw());
                if wants_reply {
                    DispatchOutcome::err_reply(
                        e.as_raw(),
                        HeliosErrorCode::InternalError,
                        format!("vkCreateSemaphore failed: {e:?}"),
                    )
                } else {
                    DispatchOutcome::none()
                }
            }
        }
    }

    pub(crate) fn handle_create_event(
        &mut self,
        req: CreateEventReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let eci = vk::EventCreateInfo::default().flags(vk::EventCreateFlags::from_raw(req.flags));
        // SAFETY: `eci` is valid.
        match unsafe { self.device.create_event(&eci, None) } {
            Ok(vk_ev) => {
                if let Err(e) = self.events.insert(req.event_handle, vk_ev) {
                    // SAFETY: Clean up event on slab insert failure.
                    unsafe {
                        self.device.destroy_event(vk_ev, None);
                    }
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_EVENT,
                        req.event_handle,
                        e.vk_result(),
                        HeliosErrorCode::InvalidHandle,
                        format!("CreateEvent slab insert failed: {e:?}"),
                        status_block,
                    );
                }
                self.ok_if_sync(wants_reply)
            }
            Err(e) => {
                let _ = self.events.insert_poisoned(req.event_handle, e.as_raw());
                self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_CREATE_EVENT,
                    req.event_handle,
                    e.as_raw(),
                    HeliosErrorCode::InternalError,
                    format!("vkCreateEvent failed: {e:?}"),
                    status_block,
                )
            }
        }
    }

    pub(crate) fn handle_set_event(&self, req: SetEventReq, wants_reply: bool) -> DispatchOutcome {
        if let Ok(&ev) = self.events.get(req.event_handle) {
            // SAFETY: `ev` belongs to `self.device`.
            let _ = unsafe { self.device.set_event(ev) };
        }
        self.ok_if_sync(wants_reply)
    }

    pub(crate) fn handle_reset_event(
        &self,
        req: ResetEventReq,
        wants_reply: bool,
    ) -> DispatchOutcome {
        if let Ok(&ev) = self.events.get(req.event_handle) {
            // SAFETY: `ev` belongs to `self.device`.
            let _ = unsafe { self.device.reset_event(ev) };
        }
        self.ok_if_sync(wants_reply)
    }

    pub(crate) fn handle_get_event_status(&self, req: GetEventStatusReq) -> DispatchOutcome {
        let Ok(&ev) = self.events.get(req.event_handle) else {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                HeliosErrorCode::InvalidHandle,
                "unknown event handle",
            );
        };
        // SAFETY: `ev` belongs to `self.device`.
        let vk_res = match unsafe { self.device.get_event_status(ev) } {
            Ok(true) => vk::Result::EVENT_SET.as_raw(),
            Ok(false) => vk::Result::EVENT_RESET.as_raw(),
            Err(e) => e.as_raw(),
        };
        let mut w = BinWriter::new();
        VkResultResp { vk_result: vk_res }.encode(&mut w);
        DispatchOutcome::ok_reply(w.into_vec())
    }

    pub(crate) fn handle_signal_semaphore(
        &self,
        req: SignalSemaphoreReq,
        wants_reply: bool,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        if !self.supports_timeline_sem {
            return self.ok_if_sync(wants_reply);
        }
        let Ok(sem) = self.semaphores.get(req.semaphore_handle) else {
            return if wants_reply {
                DispatchOutcome::err_reply(
                    vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                    HeliosErrorCode::InvalidHandle,
                    "unknown semaphore handle",
                )
            } else {
                DispatchOutcome::none()
            };
        };
        if !sem.is_timeline {
            return if wants_reply {
                DispatchOutcome::err_reply(
                    vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                    HeliosErrorCode::InvalidHandle,
                    "SignalSemaphore requires a timeline semaphore",
                )
            } else {
                DispatchOutcome::none()
            };
        }
        let si = vk::SemaphoreSignalInfo::default()
            .semaphore(sem.vk_semaphore)
            .value(req.value);
        // SAFETY: `sem.vk_semaphore` belongs to `self.device`.
        let res = unsafe { self.device.signal_semaphore(&si) };
        if res.is_ok() {
            if let (Some(slot), Some(sb)) = (sem.sync_slot_idx, status_block) {
                sb.write_sync_slot(slot, req.value);
            }
        }
        if wants_reply {
            let mut w = BinWriter::new();
            VkResultResp {
                vk_result: res.err().map_or(0, |e| e.as_raw()),
            }
            .encode(&mut w);
            DispatchOutcome::ok_reply(w.into_vec())
        } else {
            DispatchOutcome::none()
        }
    }

    pub(crate) fn handle_wait_semaphores(
        &self,
        req: WaitSemaphoresReq,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        if !self.supports_timeline_sem {
            let mut w = BinWriter::new();
            VkResultResp {
                vk_result: vk::Result::ERROR_FEATURE_NOT_PRESENT.as_raw(),
            }
            .encode(&mut w);
            return DispatchOutcome::ok_reply(w.into_vec());
        }
        if req.semaphores.len() != req.values.len() {
            return self.malformed(true);
        }
        let mut vk_sems = Vec::with_capacity(req.semaphores.len());
        let mut vals = Vec::with_capacity(req.values.len());
        let mut handles = Vec::with_capacity(req.semaphores.len());
        for (&sh, &v) in req.semaphores.iter().zip(req.values.iter()) {
            let Ok(sem) = self.semaphores.get(sh) else {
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
        let res = if vk_sems.is_empty() {
            Ok(())
        } else {
            let wi = vk::SemaphoreWaitInfo::default()
                .flags(vk::SemaphoreWaitFlags::from_raw(req.flags))
                .semaphores(&vk_sems)
                .values(&vals);
            // SAFETY: All semaphores belong to `self.device`.
            unsafe { self.device.wait_semaphores(&wi, req.timeout_ns) }
        };
        if let Some(sb) = status_block {
            for sh in handles {
                if let Ok(sem) = self.semaphores.get(sh) {
                    if let Some(slot) = sem.sync_slot_idx {
                        // SAFETY: `sem.vk_semaphore` belongs to `self.device`.
                        if let Ok(cur) =
                            unsafe { self.device.get_semaphore_counter_value(sem.vk_semaphore) }
                        {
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

    pub(crate) fn handle_get_semaphore_counter(
        &self,
        req: GetSemaphoreCounterReq,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        if !self.supports_timeline_sem {
            let mut w = BinWriter::new();
            GetSemaphoreCounterResp {
                vk_result: vk::Result::ERROR_FEATURE_NOT_PRESENT.as_raw(),
                value: 0,
            }
            .encode(&mut w);
            return DispatchOutcome::ok_reply(w.into_vec());
        }
        let Ok(sem) = self.semaphores.get(req.semaphore_handle) else {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                HeliosErrorCode::InvalidHandle,
                "unknown semaphore handle",
            );
        };
        if !sem.is_timeline {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                HeliosErrorCode::InvalidHandle,
                "GetSemaphoreCounter requires a timeline semaphore",
            );
        }
        // SAFETY: `sem.vk_semaphore` belongs to `self.device`.
        match unsafe { self.device.get_semaphore_counter_value(sem.vk_semaphore) } {
            Ok(value) => {
                if let (Some(slot), Some(sb)) = (sem.sync_slot_idx, status_block) {
                    sb.write_sync_slot(slot, value);
                }
                let mut w = BinWriter::new();
                GetSemaphoreCounterResp {
                    vk_result: 0,
                    value,
                }
                .encode(&mut w);
                DispatchOutcome::ok_reply(w.into_vec())
            }
            Err(e) => {
                let mut w = BinWriter::new();
                GetSemaphoreCounterResp {
                    vk_result: e.as_raw(),
                    value: 0,
                }
                .encode(&mut w);
                DispatchOutcome::ok_reply(w.into_vec())
            }
        }
    }
}

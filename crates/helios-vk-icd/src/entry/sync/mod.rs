//! Fences, binary/timeline semaphores, SHM `fence_epoch` fast path, and `vkQueueSubmit`/`2`.

mod submit;

pub(crate) use submit::*;

use crate::*;

// ---------------------------------------------------------------------------
// Fences, Semaphores (~15 ns monotonic `fence_epoch` SHM fast path) & QueueSubmit2
// ---------------------------------------------------------------------------

pub(crate) unsafe extern "system" fn vk_create_fence(
    device: vk::Device,
    p_create_info: *const vk::FenceCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_fence: *mut vk::Fence,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_fence.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let signaled = ci.flags.contains(vk::FenceCreateFlags::SIGNALED);
        let (fence_h, sync_slot) = {
            let mut h = dev.handles.lock();
            let Some(fh) = h.alloc(HandleType::Fence, |q| dev.transport.consumed_cmd_seq(q)) else {
                return vk::Result::ERROR_TOO_MANY_OBJECTS;
            };
            let slot = h.alloc_sync_slot_with_consumed(|q| dev.transport.consumed_cmd_seq(q));
            (fh, slot)
        };
        let mut w = BinWriter::with_capacity(16);
        CreateFenceReq {
            fence_handle: fence_h,
            signaled,
            sync_slot_idx: sync_slot,
        }
        .encode(&mut w);
        let Ok((q, seq)) =
            dev.transport
                .send_async(OP_VK_CREATE_FENCE, 0, dev.context_id, w.as_slice())
        else {
            let mut h = dev.handles.lock();
            h.free_sync_slot_quarantined(sync_slot, 0, 0);
            h.free_quarantined(HandleType::Fence, fence_h, 0, 0);
            return vk::Result::ERROR_DEVICE_LOST;
        };
        // H3 fix: read the current value of `sync_slot` in `HostStatusBlock` and start
        // `expected_epoch` strictly above it (`cur + 1`) so recycling a previously signaled
        // `sync_slot` can never cause a stale ABA false-positive in `vkGetFenceStatus`.
        let current_slot_val = dev.transport.read_sync_slot(sync_slot).unwrap_or(0);
        let mut h = dev.handles.lock();
        h.fences.insert(
            fence_h.raw(),
            FenceState::new(
                sync_slot,
                current_slot_val,
                signaled,
                OriginStamp {
                    origin_queue: q,
                    origin_seq: seq,
                },
            ),
        );
        h.stamp_origin(fence_h, q, seq);
        // SAFETY: `p_fence` checked non-null above.
        unsafe {
            *p_fence = vk::Fence::from_raw(fence_h.raw());
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_destroy_fence(
    device: vk::Device,
    fence: vk::Fence,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        if fence == vk::Fence::null() {
            return;
        }
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        let fh = HeliosHandle(fence.as_raw());
        let q = dev.transport.select_thread_queue();
        dev.transport.barrier_all_queues_on(q, dev.context_id);
        let mut w = BinWriter::with_capacity(16);
        DestroyHandleReq { handle: fh }.encode(&mut w);
        let (q_used, seq) = dev
            .transport
            .send_async_on_queue(q, OP_VK_DESTROY_FENCE, 0, dev.context_id, w.as_slice())
            .unwrap_or((q, 0));
        let mut h = dev.handles.lock();
        if let Some(st) = h.fences.remove(&fh.raw()) {
            h.free_sync_slot_quarantined(st.sync_slot, q_used, seq);
        }
        h.free_quarantined(HandleType::Fence, fh, q_used, seq);
    });
}

pub(crate) unsafe extern "system" fn vk_reset_fences(
    device: vk::Device,
    fence_count: u32,
    p_fences: *const vk::Fence,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if fence_count == 0 {
            return vk::Result::SUCCESS;
        }
        if p_fences.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: Caller supplies `fence_count` fences.
        let fences: Vec<HeliosHandle> =
            unsafe { slice::from_raw_parts(p_fences, fence_count as usize) }
                .iter()
                .map(|f| HeliosHandle(f.as_raw()))
                .collect();
        let q = dev.transport.select_thread_queue();
        vk13::ensure_deps_on_queue(&dev, q, &fences);
        let mut w = BinWriter::with_capacity(16 + fences.len() * 8);
        if (ResetFencesReq {
            fences: fences.clone(),
        })
        .encode(&mut w)
        .is_err()
        {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let Ok((q_used, seq)) = dev.transport.send_async_on_queue(
            q,
            OP_VK_RESET_FENCES,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        // CRITICAL (F3): Increment monotonic `expected_epoch` on every reset fence so stale
        // signals from earlier epochs can NEVER satisfy a post-reset `vkGetFenceStatus` / `vkWaitForFences`!
        let mut h = dev.handles.lock();
        for fh in fences {
            if let Some(st) = h.fences.get_mut(&fh.raw()) {
                st.expected_epoch = st.expected_epoch.saturating_add(1);
                st.signaled_at_create = false;
                st.origin = OriginStamp {
                    origin_queue: q_used,
                    origin_seq: seq,
                };
            }
            h.stamp_origin(fh, q_used, seq);
        }
        vk::Result::SUCCESS
    })
}

pub(crate) fn check_fence_signaled_fast(
    dev: &Arc<IcdDeviceInner>,
    fence: HeliosHandle,
) -> Option<bool> {
    let st = dev.handles.lock().fences.get(&fence.raw()).copied()?;
    if st.signaled_at_create {
        return Some(true);
    }
    let val = dev.transport.read_sync_slot(st.sync_slot)?;
    Some(val >= st.expected_epoch)
}

pub(crate) unsafe extern "system" fn vk_get_fence_status(
    device: vk::Device,
    fence: vk::Fence,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if dev.transport.is_device_lost() {
            return vk::Result::ERROR_DEVICE_LOST;
        }
        let fh = HeliosHandle(fence.as_raw());
        // ~15 ns zero-RTT fast path via `HostStatusBlock::sync_slots`!
        if let Some(signaled) = check_fence_signaled_fast(&dev, fh) {
            return if signaled {
                if dev.memory.lock().has_pending_gpu_readbacks() {
                    let q = dev.transport.select_thread_queue();
                    sync_mapped_shadows_from_host(&dev, q);
                }
                vk::Result::SUCCESS
            } else {
                vk::Result::NOT_READY
            };
        }
        let q = dev.transport.select_thread_queue();
        vk13::ensure_deps_on_queue(&dev, q, &[fh]);
        let mut w = BinWriter::with_capacity(16);
        DestroyHandleReq { handle: fh }.encode(&mut w);
        match dev.transport.call_sync_on_queue(
            q,
            OP_VK_GET_FENCE_STATUS,
            0,
            dev.context_id,
            w.as_slice(),
        ) {
            Ok((_, bytes)) => {
                let mut r = BinReader::new(&bytes);
                let vr = VkResultResp::decode(&mut r)
                    .map(|vr| vk::Result::from_raw(vr.vk_result))
                    .unwrap_or(vk::Result::ERROR_DEVICE_LOST);
                if vr == vk::Result::SUCCESS && dev.memory.lock().has_pending_gpu_readbacks() {
                    sync_mapped_shadows_from_host(&dev, q);
                }
                vr
            }
            Err(_) => vk::Result::ERROR_DEVICE_LOST,
        }
    })
}

pub(crate) unsafe extern "system" fn vk_wait_for_fences(
    device: vk::Device,
    fence_count: u32,
    p_fences: *const vk::Fence,
    wait_all: vk::Bool32,
    timeout: u64,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if dev.transport.is_device_lost() {
            return vk::Result::ERROR_DEVICE_LOST;
        }
        if fence_count == 0 {
            return vk::Result::SUCCESS;
        }
        if p_fences.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: Caller supplies `fence_count` fences.
        let raw_fences = unsafe { slice::from_raw_parts(p_fences, fence_count as usize) };
        let all = wait_all != vk::FALSE;
        let _fence_fg = crate::transport::flight_recorder::InFlightGuard::enter(
            crate::transport::flight_recorder::KIND_FENCE_WAIT,
            crate::transport::flight_recorder::STAGE_FENCE_SPIN,
            0,
            OP_VK_WAIT_FOR_FENCES,
            fence_count as u64,
            timeout,
        );

        // Zero-RTT local wait via `HostStatusBlock::sync_slots`: snapshots each fence's
        // `(sync_slot, expected_epoch, signaled_at_create)` ONCE under `dev.handles.lock()`
        // before entering the spin loop, eliminating mutex contention on `dev.handles` during
        // active waits while never blocking host SHM queue workers!
        if dev.transport.is_shm() {
            #[derive(Clone, Copy)]
            struct FenceSlotTarget {
                sync_slot: u16,
                expected_epoch: u64,
                signaled_at_create: bool,
            }
            let mut inline_slots = [FenceSlotTarget {
                sync_slot: 0,
                expected_epoch: 0,
                signaled_at_create: false,
            }; 8];
            let mut heap_slots: Vec<FenceSlotTarget> = Vec::new();
            let resolved_all = {
                let h = dev.handles.lock();
                let mut ok = true;
                if raw_fences.len() <= inline_slots.len() {
                    for (i, f) in raw_fences.iter().enumerate() {
                        if let Some(st) = h.fences.get(&f.as_raw()) {
                            inline_slots[i] = FenceSlotTarget {
                                sync_slot: st.sync_slot,
                                expected_epoch: st.expected_epoch,
                                signaled_at_create: st.signaled_at_create,
                            };
                        } else {
                            ok = false;
                            break;
                        }
                    }
                } else {
                    heap_slots.reserve(raw_fences.len());
                    for f in raw_fences {
                        if let Some(st) = h.fences.get(&f.as_raw()) {
                            heap_slots.push(FenceSlotTarget {
                                sync_slot: st.sync_slot,
                                expected_epoch: st.expected_epoch,
                                signaled_at_create: st.signaled_at_create,
                            });
                        } else {
                            ok = false;
                            break;
                        }
                    }
                }
                ok
            };
            if resolved_all {
                let targets: &[FenceSlotTarget] = if raw_fences.len() <= inline_slots.len() {
                    &inline_slots[..raw_fences.len()]
                } else {
                    &heap_slots
                };
                if let Some(first) = targets.first() {
                    _fence_fg.set_extra(
                        ((first.sync_slot as u64) << 48)
                            | (first.expected_epoch & 0x0000_FFFF_FFFF_FFFF),
                    );
                }
                let check_all = || -> Option<bool> {
                    let mut any_sig = false;
                    let mut all_sig = true;
                    for t in targets {
                        let s = if t.signaled_at_create {
                            true
                        } else {
                            dev.transport.read_sync_slot(t.sync_slot)? >= t.expected_epoch
                        };
                        any_sig |= s;
                        all_sig &= s;
                    }
                    Some(if all { all_sig } else { any_sig })
                };
                if let Some(signaled_now) = check_all() {
                    if signaled_now {
                        if dev.memory.lock().has_pending_gpu_readbacks() {
                            let q = dev.transport.select_thread_queue();
                            sync_mapped_shadows_from_host(&dev, q);
                        }
                        return vk::Result::SUCCESS;
                    }
                    if timeout == 0 {
                        return vk::Result::TIMEOUT;
                    }
                    let start = Instant::now();
                    let spin_us = if cfg!(target_os = "windows") {
                        500
                    } else {
                        100
                    };
                    let spin_deadline = start.checked_add(Duration::from_micros(spin_us));
                    let total_deadline = if timeout == u64::MAX {
                        None
                    } else {
                        start.checked_add(Duration::from_nanos(timeout))
                    };
                    let mut spin_iter = 0u32;
                    let mut spinning = true;
                    let mut yields = 0u32;
                    let mut sleep_us = 100u64;
                    loop {
                        if dev.transport.is_device_lost() {
                            return vk::Result::ERROR_DEVICE_LOST;
                        }
                        if let Some(true) = check_all() {
                            if dev.memory.lock().has_pending_gpu_readbacks() {
                                let q = dev.transport.select_thread_queue();
                                sync_mapped_shadows_from_host(&dev, q);
                            }
                            return vk::Result::SUCCESS;
                        }
                        if spinning {
                            spin_iter = spin_iter.wrapping_add(1);
                            if (spin_iter & 15) != 0 {
                                std::hint::spin_loop();
                                continue;
                            }
                            let now = Instant::now();
                            if total_deadline.is_some_and(|dl| now >= dl) {
                                return vk::Result::TIMEOUT;
                            }
                            if spin_deadline.is_some_and(|sd| now < sd) {
                                std::hint::spin_loop();
                                continue;
                            }
                            spinning = false;
                        }
                        let now = Instant::now();
                        if let Some(dl) = total_deadline {
                            if now >= dl {
                                return vk::Result::TIMEOUT;
                            }
                        }
                        if yields < 16 {
                            yields += 1;
                            std::thread::yield_now();
                        } else {
                            let nap = Duration::from_micros(sleep_us);
                            let capped = total_deadline
                                .map_or(nap, |dl| nap.min(dl.saturating_duration_since(now)));
                            if !capped.is_zero() {
                                vk13::sleep_high_res(capped);
                            }
                            sleep_us = (sleep_us * 2).min(500);
                        }
                    }
                }
            }
        }

        let fences: Vec<HeliosHandle> = raw_fences
            .iter()
            .map(|f| HeliosHandle(f.as_raw()))
            .collect();

        // Fall through to Class C Sync `OP_VK_WAIT_FOR_FENCES` in bounded adaptive slices
        // (`2 -> 4 -> 8 -> 16 ms` on stream transports, `25 ms` on SHM fallback) so a fence
        // waiter never blocks indefinitely OR starves sibling `shadow_flush` / `vkQueueSubmit`
        // threads waiting on `st.stream.lock()`.
        let t_wait = if helios_profile_enabled() {
            Some(Instant::now())
        } else {
            None
        };
        let q = dev.transport.select_thread_queue();
        vk13::ensure_deps_on_queue(&dev, q, &fences);
        let total_deadline = if timeout == u64::MAX {
            None
        } else {
            Instant::now().checked_add(Duration::from_nanos(timeout))
        };
        let is_stream = !dev.transport.is_shm();
        let mut cur_slice_ns: u64 = if is_stream { 2_000_000 } else { 25_000_000 };
        let max_slice_ns: u64 = if is_stream { 16_000_000 } else { 25_000_000 };
        loop {
            if dev.transport.is_device_lost() {
                return vk::Result::ERROR_DEVICE_LOST;
            }
            let slice_ns = match total_deadline {
                None => cur_slice_ns,
                Some(dl) => {
                    let rem = dl.saturating_duration_since(Instant::now());
                    if rem.is_zero() && timeout != 0 {
                        return vk::Result::TIMEOUT;
                    }
                    (rem.as_nanos().min(cur_slice_ns as u128)) as u64
                }
            };
            let mut w = BinWriter::with_capacity(32 + fences.len() * 8);
            if (WaitForFencesReq {
                fences: fences.clone(),
                wait_all: all,
                timeout_ns: slice_ns,
            })
            .encode(&mut w)
            .is_err()
            {
                return vk::Result::ERROR_INITIALIZATION_FAILED;
            }
            match dev.transport.call_sync_on_queue_with_timeout(
                q,
                OP_VK_WAIT_FOR_FENCES,
                0,
                dev.context_id,
                w.as_slice(),
                Some(Duration::from_secs(5)),
            ) {
                Ok((_, bytes)) => {
                    let mut r = BinReader::new(&bytes);
                    let vr = VkResultResp::decode(&mut r)
                        .map(|vr| vk::Result::from_raw(vr.vk_result))
                        .unwrap_or(vk::Result::ERROR_DEVICE_LOST);
                    if vr == vk::Result::SUCCESS {
                        if dev.memory.lock().has_pending_gpu_readbacks() {
                            sync_mapped_shadows_from_host(&dev, q);
                        }
                        if let Some(st) = t_wait {
                            let ms = st.elapsed().as_secs_f64() * 1000.0;
                            if ms >= 5.0 {
                                helios_profile_log(format_args!(
                                    "[HELIOS_PROFILE] wait_fence_stream count={} dt={:.1}ms res=SUCCESS",
                                    fences.len(),
                                    ms
                                ));
                            }
                        }
                        return vk::Result::SUCCESS;
                    }
                    if vr != vk::Result::TIMEOUT || timeout == 0 {
                        return vr;
                    }
                    if is_stream {
                        cur_slice_ns = (cur_slice_ns * 2).min(max_slice_ns);
                        // Yield so any sibling `dxvk-cs` thread queued on `st.stream.lock()` can
                        // flush pending submits before we re-enter `OP_VK_WAIT_FOR_FENCES`.
                        std::thread::yield_now();
                    }
                }
                Err(_) => return vk::Result::ERROR_DEVICE_LOST,
            }
        }
    })
}

pub(crate) unsafe extern "system" fn vk_create_semaphore(
    device: vk::Device,
    p_create_info: *const vk::SemaphoreCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_semaphore: *mut vk::Semaphore,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_semaphore.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let (is_timeline, initial_value) = unsafe {
            find_pnext_const::<vk::SemaphoreTypeCreateInfo<'_>>(
                ci.p_next,
                vk::StructureType::SEMAPHORE_TYPE_CREATE_INFO,
            )
            .map(|t| {
                (
                    t.semaphore_type == vk::SemaphoreType::TIMELINE,
                    t.initial_value,
                )
            })
            .unwrap_or((false, 0))
        };
        let (_, win32_export) = unsafe { vk13::parse_export_semaphore_pnext(ci.p_next) };
        let (sem_h, sync_slot) = {
            let mut h = dev.handles.lock();
            let Some(sh) = h.alloc(HandleType::Semaphore, |q| dev.transport.consumed_cmd_seq(q))
            else {
                return vk::Result::ERROR_TOO_MANY_OBJECTS;
            };
            let slot = if is_timeline {
                h.alloc_sync_slot_with_consumed(|q| dev.transport.consumed_cmd_seq(q))
            } else {
                u16::MAX
            };
            (sh, slot)
        };
        let mut w = BinWriter::with_capacity(32);
        CreateSemaphoreReq {
            semaphore_handle: sem_h,
            is_timeline,
            initial_value,
            sync_slot_idx: sync_slot,
        }
        .encode(&mut w);
        let Ok((q, seq)) =
            dev.transport
                .send_async(OP_VK_CREATE_SEMAPHORE, 0, dev.context_id, w.as_slice())
        else {
            let mut h = dev.handles.lock();
            h.free_sync_slot_quarantined(sync_slot, 0, 0);
            h.free_quarantined(HandleType::Semaphore, sem_h, 0, 0);
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let mut h = dev.handles.lock();
        h.register_semaphore(
            sem_h,
            is_timeline,
            sync_slot,
            OriginStamp {
                origin_queue: q,
                origin_seq: seq,
            },
            win32_export,
        );
        h.stamp_origin(sem_h, q, seq);
        // SAFETY: `p_semaphore` checked non-null above.
        unsafe {
            *p_semaphore = vk::Semaphore::from_raw(sem_h.raw());
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_destroy_semaphore(
    device: vk::Device,
    semaphore: vk::Semaphore,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        if semaphore == vk::Semaphore::null() {
            return;
        }
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        let sh = HeliosHandle(semaphore.as_raw());
        let (released, free_guest_slot) = dev.handles.lock().release_semaphore(sh);
        vk13::destroy_host_semaphore_if_unreferenced(&dev, released);
        if free_guest_slot {
            dev.handles
                .lock()
                .free_quarantined(HandleType::Semaphore, sh, 0, 0);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_get_semaphore_counter_value(
    device: vk::Device,
    semaphore: vk::Semaphore,
    p_value: *mut u64,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_value.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let sh = HeliosHandle(semaphore.as_raw());
        let payload_info = dev.handles.lock().semaphore_payload_info(sh);
        let host_sh = payload_info.map_or(sh, |(h, _, _, _)| h);
        if let Some((_, is_timeline, sync_slot, origin)) = payload_info {
            // Only use SHM fast-read once the host has processed `OP_VK_CREATE_SEMAPHORE`
            // (which initializes `sync_slot` with `initial_value`) so stale slot values or
            // uninitialized 0s can never be observed.
            if is_timeline
                && sync_slot != u16::MAX
                && dev.transport.consumed_cmd_seq(origin.origin_queue) >= origin.origin_seq
            {
                if let Some(val) = dev.transport.read_sync_slot(sync_slot) {
                    // SAFETY: `p_value` checked non-null above.
                    unsafe {
                        *p_value = val;
                    }
                    return vk::Result::SUCCESS;
                }
            }
        }
        let q = dev.transport.select_thread_queue();
        vk13::ensure_deps_on_queue(&dev, q, &[host_sh]);
        let mut w = BinWriter::with_capacity(16);
        DestroyHandleReq { handle: host_sh }.encode(&mut w);
        match dev.transport.call_sync_on_queue(
            q,
            OP_VK_GET_SEMAPHORE_COUNTER,
            0,
            dev.context_id,
            w.as_slice(),
        ) {
            Ok((_, bytes)) => {
                let mut r = BinReader::new(&bytes);
                if let (Ok(res), Ok(val)) = (r.read_i32(), r.read_u64()) {
                    // SAFETY: `p_value` checked non-null above.
                    unsafe {
                        *p_value = val;
                    }
                    vk::Result::from_raw(res)
                } else {
                    vk::Result::ERROR_DEVICE_LOST
                }
            }
            Err(_) => vk::Result::ERROR_DEVICE_LOST,
        }
    })
}

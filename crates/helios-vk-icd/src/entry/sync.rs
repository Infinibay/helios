//! Fences, binary/timeline semaphores, SHM `fence_epoch` fast path, and `vkQueueSubmit`/`2`.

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
                let q = dev.transport.select_thread_queue();
                sync_mapped_shadows_from_host(&dev, q);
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
                if vr == vk::Result::SUCCESS {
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
        let fences: Vec<HeliosHandle> =
            unsafe { slice::from_raw_parts(p_fences, fence_count as usize) }
                .iter()
                .map(|f| HeliosHandle(f.as_raw()))
                .collect();
        let all = wait_all != vk::FALSE;

        // Zero-RTT local wait via `HostStatusBlock::sync_slots`: never blocks the host SHM
        // queue worker thread (eliminates single-queue multithreaded wait-before-signal deadlocks
        // and stale worker hangs when a guest process exits mid-wait).
        if dev.transport.is_shm() {
            let check_all = || -> Option<bool> {
                let mut any_sig = false;
                let mut all_sig = true;
                for &fh in &fences {
                    let s = check_fence_signaled_fast(&dev, fh)?;
                    any_sig |= s;
                    all_sig &= s;
                }
                Some(if all { all_sig } else { any_sig })
            };
            if let Some(signaled_now) = check_all() {
                if signaled_now {
                    let q = dev.transport.select_thread_queue();
                    sync_mapped_shadows_from_host(&dev, q);
                    return vk::Result::SUCCESS;
                }
                if timeout == 0 {
                    return vk::Result::TIMEOUT;
                }
                let start = Instant::now();
                let spin_deadline = start.checked_add(Duration::from_micros(100));
                let total_deadline = if timeout == u64::MAX {
                    None
                } else {
                    start.checked_add(Duration::from_nanos(timeout))
                };
                let mut yields = 0u32;
                let mut sleep_us = 100u64;
                loop {
                    if dev.transport.is_device_lost() {
                        return vk::Result::ERROR_DEVICE_LOST;
                    }
                    if let Some(true) = check_all() {
                        let q = dev.transport.select_thread_queue();
                        sync_mapped_shadows_from_host(&dev, q);
                        return vk::Result::SUCCESS;
                    }
                    let now = Instant::now();
                    if let Some(dl) = total_deadline {
                        if now >= dl {
                            return vk::Result::TIMEOUT;
                        }
                    }
                    if spin_deadline.is_some_and(|sd| now < sd) {
                        std::hint::spin_loop();
                    } else if yields < 16 {
                        yields += 1;
                        std::thread::yield_now();
                    } else {
                        let nap = Duration::from_micros(sleep_us);
                        let capped = total_deadline
                            .map_or(nap, |dl| nap.min(dl.saturating_duration_since(now)));
                        if !capped.is_zero() {
                            std::thread::sleep(capped);
                        }
                        sleep_us = (sleep_us * 2).min(500);
                    }
                }
            }
        }

        // Fall through to Class C Sync `OP_VK_WAIT_FOR_FENCES` in bounded 25 ms slices so a
        // host queue worker can never block indefinitely on `timeout = u64::MAX`.
        let q = dev.transport.select_thread_queue();
        vk13::ensure_deps_on_queue(&dev, q, &fences);
        let total_deadline = if timeout == u64::MAX {
            None
        } else {
            Instant::now().checked_add(Duration::from_nanos(timeout))
        };
        const MAX_SLICE_NS: u64 = 25_000_000;
        loop {
            if dev.transport.is_device_lost() {
                return vk::Result::ERROR_DEVICE_LOST;
            }
            let slice_ns = match total_deadline {
                None => MAX_SLICE_NS,
                Some(dl) => {
                    let rem = dl.saturating_duration_since(Instant::now());
                    if rem.is_zero() && timeout != 0 {
                        return vk::Result::TIMEOUT;
                    }
                    (rem.as_nanos().min(MAX_SLICE_NS as u128)) as u64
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
                        sync_mapped_shadows_from_host(&dev, q);
                        return vk::Result::SUCCESS;
                    }
                    if vr != vk::Result::TIMEOUT || timeout == 0 {
                        return vr;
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
        h.semaphores.insert(
            sem_h.raw(),
            SemaphoreState {
                is_timeline,
                sync_slot,
                origin: OriginStamp {
                    origin_queue: q,
                    origin_seq: seq,
                },
            },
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
        let q = dev.transport.select_thread_queue();
        dev.transport.barrier_all_queues_on(q, dev.context_id);
        let mut w = BinWriter::with_capacity(16);
        DestroyHandleReq { handle: sh }.encode(&mut w);
        let (q_used, seq) = dev
            .transport
            .send_async_on_queue(q, OP_VK_DESTROY_SEMAPHORE, 0, dev.context_id, w.as_slice())
            .unwrap_or((q, 0));
        let mut h = dev.handles.lock();
        if let Some(st) = h.semaphores.remove(&sh.raw()) {
            h.free_sync_slot_quarantined(st.sync_slot, q_used, seq);
        }
        h.free_quarantined(HandleType::Semaphore, sh, q_used, seq);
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
        if let Some(st) = dev.handles.lock().semaphores.get(&sh.raw()).copied() {
            // Only use SHM fast-read once the host has processed `OP_VK_CREATE_SEMAPHORE`
            // (which initializes `sync_slot` with `initial_value`) so stale slot values or
            // uninitialized 0s can never be observed.
            if st.is_timeline
                && st.sync_slot != u16::MAX
                && dev.transport.consumed_cmd_seq(st.origin.origin_queue) >= st.origin.origin_seq
            {
                if let Some(val) = dev.transport.read_sync_slot(st.sync_slot) {
                    // SAFETY: `p_value` checked non-null above.
                    unsafe {
                        *p_value = val;
                    }
                    return vk::Result::SUCCESS;
                }
            }
        }
        let q = dev.transport.select_thread_queue();
        vk13::ensure_deps_on_queue(&dev, q, &[sh]);
        let mut w = BinWriter::with_capacity(16);
        DestroyHandleReq { handle: sh }.encode(&mut w);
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

pub(crate) fn submit_batch(
    dev: &Arc<IcdDeviceInner>,
    qf: u32,
    qi: u32,
    wait_sems: Vec<SemaphoreSubmitDesc>,
    signal_sems: Vec<SemaphoreSubmitDesc>,
    cmd_streams: Vec<Vec<u8>>,
    fence: vk::Fence,
) -> vk::Result {
    if dev.transport.is_device_lost() {
        return vk::Result::ERROR_DEVICE_LOST;
    }
    let q = dev.transport.select_thread_queue();
    // H8 fix: flush any persistently mapped `HostShadow` fallback allocations before submitting
    // so `HOST_COHERENT` writes are visible to the host GPU even when `vkUnmapMemory` /
    // `vkFlushMappedMemoryRanges` was not called. (`COHERENT_SHM` returns empty = 0 overhead!)
    // Hold `shadow_readback_lock` across BOTH dirty-block extraction AND `OP_VK_WRITE_MEMORY_RANGE`
    // enqueueing so no sibling thread can call `barrier_all_queues_on` or read back stale pre-flush
    // bytes before every dirty block is already in the SHM ring!
    let t_prof = if helios_profile_enabled() {
        Some(Instant::now())
    } else {
        None
    };
    let shadow_bytes: usize = {
        let _sync_guard = dev.shadow_readback_lock.lock();
        let shadow_flushes = dev.memory.lock().flush_all_mapped_shadows();
        let bytes: usize = shadow_flushes.iter().map(|(_, _, d)| d.len()).sum();
        for (mem_h, offset, data) in shadow_flushes {
            write_memory_range_chunked(dev, q, mem_h, offset, &data);
        }
        bytes
    };
    if let Some(start) = t_prof {
        if shadow_bytes > 0 {
            eprintln!(
                "[HELIOS_PROFILE] shadow_flush bytes={} KiB dt={:.1}ms",
                shadow_bytes / 1024,
                start.elapsed().as_secs_f64() * 1000.0
            );
        }
    }

    let fence_h = HeliosHandle(fence.as_raw());
    let mut deps = Vec::with_capacity(wait_sems.len() + signal_sems.len() + 1);
    for s in &wait_sems {
        deps.push(s.semaphore_handle);
    }
    for s in &signal_sems {
        deps.push(s.semaphore_handle);
    }
    if !fence_h.is_null() {
        deps.push(fence_h);
    }
    // Enforce cross-queue causal ordering (`OP_CTRL_WAIT_QUEUE_SEQ`) across ALL sibling queues
    // before submitting GPU work so pipelines, buffers, images, and descriptor updates created on
    // worker threads (e.g. Blender shader compilation / DXVK CS threads) are guaranteed visible.
    dev.transport.barrier_all_queues_on(q, dev.context_id);
    vk13::ensure_deps_on_queue(dev, q, &deps);

    let fence_signal_epoch = if !fence_h.is_null() {
        dev.handles
            .lock()
            .fences
            .get(&fence_h.raw())
            .map(|f| f.expected_epoch)
            .unwrap_or(1)
    } else {
        0
    };

    // Split multi-command-buffer batches if their combined HCMD payload exceeds 8 MiB so no
    // submission can overflow `MAX_STREAM_PACKET_LEN` (16 MiB). On a FIFO Vulkan queue,
    // attaching wait semaphores to the first chunk and signal semaphores + fence to the final
    // chunk preserves exact submission ordering and synchronization semantics.
    const MAX_SUBMIT_CMD_BYTES: usize = 8 * 1024 * 1024;
    let total_cmd_bytes: usize = cmd_streams.iter().map(Vec::len).sum();
    let chunks: Vec<Vec<Vec<u8>>> =
        if cmd_streams.len() <= 1 || total_cmd_bytes <= MAX_SUBMIT_CMD_BYTES {
            vec![cmd_streams]
        } else {
            let mut out: Vec<Vec<Vec<u8>>> = Vec::new();
            let mut cur: Vec<Vec<u8>> = Vec::new();
            let mut cur_bytes = 0usize;
            for s in cmd_streams {
                if !cur.is_empty() && cur_bytes.saturating_add(s.len()) > MAX_SUBMIT_CMD_BYTES {
                    out.push(std::mem::take(&mut cur));
                    cur_bytes = 0;
                }
                cur_bytes = cur_bytes.saturating_add(s.len());
                cur.push(s);
            }
            if !cur.is_empty() {
                out.push(cur);
            }
            out
        };

    let chunk_count = chunks.len();
    let mut final_origin: Option<(u16, u64)> = None;
    let mut wait_opt = Some(wait_sems);
    for (ci, chunk_streams) in chunks.into_iter().enumerate() {
        let is_last = ci + 1 == chunk_count;
        let req = QueueSubmit2Req {
            queue_family_index: qf,
            queue_index: qi,
            fence_handle: if is_last { fence_h } else { HeliosHandle::NULL },
            fence_signal_epoch: if is_last { fence_signal_epoch } else { 0 },
            wait_semaphores: wait_opt.take().unwrap_or_default(),
            signal_semaphores: if is_last {
                signal_sems.clone()
            } else {
                Vec::new()
            },
            cmd_streams: chunk_streams,
        };
        let mut w = BinWriter::with_capacity(256);
        if let Err(e) = req.encode(&mut w) {
            log::error!("helios-vk-icd: QueueSubmit2Req encode failed: {e:?}");
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        match dev.transport.send_async_on_queue(
            q,
            OP_VK_QUEUE_SUBMIT2,
            0,
            dev.context_id,
            w.as_slice(),
        ) {
            Ok((q_used, seq)) => {
                if is_last {
                    final_origin = Some((q_used, seq));
                }
            }
            Err(e) => {
                log::error!("helios-vk-icd: OP_VK_QUEUE_SUBMIT2 send failed: {e:?}");
                return vk::Result::ERROR_DEVICE_LOST;
            }
        }
    }
    if let Some((q_used, seq)) = final_origin {
        let mut h = dev.handles.lock();
        if !fence_h.is_null() {
            h.stamp_origin(fence_h, q_used, seq);
        }
        for s in &signal_sems {
            h.stamp_origin(s.semaphore_handle, q_used, seq);
        }
    }
    vk::Result::SUCCESS
}

pub(crate) unsafe extern "system" fn vk_queue_submit(
    queue: vk::Queue,
    submit_count: u32,
    p_submits: *const vk::SubmitInfo<'_>,
    fence: vk::Fence,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `queue` is a valid dispatchable `IcdQueue`.
        let Some((dev, qf, qi)) = (unsafe { queue_ref_from_vk(queue) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if submit_count == 0 {
            if fence != vk::Fence::null() {
                return submit_batch(&dev, qf, qi, Vec::new(), Vec::new(), Vec::new(), fence);
            }
            return vk::Result::SUCCESS;
        }
        if p_submits.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: Caller supplies `submit_count` submit infos.
        let submits = unsafe { slice::from_raw_parts(p_submits, submit_count as usize) };
        for (idx, si) in submits.iter().enumerate() {
            // M2 fix: parse optional `VkTimelineSemaphoreSubmitInfo` from `si.p_next`.
            // SAFETY: `si.p_next` is a valid Vulkan `pNext` chain.
            let (wait_vals, sig_vals): (&[u64], &[u64]) = unsafe {
                find_pnext_const::<vk::TimelineSemaphoreSubmitInfo<'_>>(
                    si.p_next,
                    vk::StructureType::TIMELINE_SEMAPHORE_SUBMIT_INFO,
                )
                .map(|tl| {
                    let wv = if tl.wait_semaphore_value_count > 0
                        && !tl.p_wait_semaphore_values.is_null()
                    {
                        slice::from_raw_parts(
                            tl.p_wait_semaphore_values,
                            tl.wait_semaphore_value_count as usize,
                        )
                    } else {
                        &[]
                    };
                    let sv = if tl.signal_semaphore_value_count > 0
                        && !tl.p_signal_semaphore_values.is_null()
                    {
                        slice::from_raw_parts(
                            tl.p_signal_semaphore_values,
                            tl.signal_semaphore_value_count as usize,
                        )
                    } else {
                        &[]
                    };
                    (wv, sv)
                })
                .unwrap_or((&[], &[]))
            };

            let mut wait_sems = Vec::new();
            if si.wait_semaphore_count > 0 && !si.p_wait_semaphores.is_null() {
                // SAFETY: Caller supplies `wait_semaphore_count` elements.
                let sems = unsafe {
                    slice::from_raw_parts(si.p_wait_semaphores, si.wait_semaphore_count as usize)
                };
                let stages = if !si.p_wait_dst_stage_mask.is_null() {
                    unsafe {
                        slice::from_raw_parts(
                            si.p_wait_dst_stage_mask,
                            si.wait_semaphore_count as usize,
                        )
                    }
                } else {
                    &[]
                };
                for (i, &s) in sems.iter().enumerate() {
                    wait_sems.push(SemaphoreSubmitDesc {
                        semaphore_handle: HeliosHandle(s.as_raw()),
                        value: wait_vals.get(i).copied().unwrap_or(0),
                        stage_mask: stages
                            .get(i)
                            .map(|m| m.as_raw() as u64)
                            .unwrap_or(vk::PipelineStageFlags2::ALL_COMMANDS.as_raw()),
                    });
                }
            }
            let mut signal_sems = Vec::new();
            if si.signal_semaphore_count > 0 && !si.p_signal_semaphores.is_null() {
                // SAFETY: Caller supplies `signal_semaphore_count` elements.
                let sems = unsafe {
                    slice::from_raw_parts(
                        si.p_signal_semaphores,
                        si.signal_semaphore_count as usize,
                    )
                };
                for (i, &s) in sems.iter().enumerate() {
                    signal_sems.push(SemaphoreSubmitDesc {
                        semaphore_handle: HeliosHandle(s.as_raw()),
                        value: sig_vals.get(i).copied().unwrap_or(0),
                        stage_mask: vk::PipelineStageFlags2::ALL_COMMANDS.as_raw(),
                    });
                }
            }
            let mut cmd_streams = Vec::new();
            let mut gpu_write_ranges = Vec::new();
            let mut has_compute_dispatch = false;
            if si.command_buffer_count > 0 && !si.p_command_buffers.is_null() {
                // SAFETY: Caller supplies `command_buffer_count` valid `IcdCommandBuffer` handles.
                let cbs = unsafe {
                    slice::from_raw_parts(si.p_command_buffers, si.command_buffer_count as usize)
                };
                for &cb in cbs {
                    let raw_cb = cb.as_raw() as usize as *const IcdCommandBuffer;
                    if !raw_cb.is_null() {
                        let rec = unsafe { &*raw_cb }.recorder.lock();
                        cmd_streams.push(rec.finalized_bytes.clone());
                        gpu_write_ranges.extend_from_slice(&rec.gpu_write_ranges);
                        has_compute_dispatch |= rec.has_compute_dispatch;
                    }
                }
            }
            let batch_fence = if idx + 1 == submits.len() {
                fence
            } else {
                vk::Fence::null()
            };
            let res = submit_batch(
                &dev,
                qf,
                qi,
                wait_sems,
                signal_sems,
                cmd_streams,
                batch_fence,
            );
            if res != vk::Result::SUCCESS {
                return res;
            }
            // Mark GPU-written ranges ONLY after `submit_batch` has flushed CPU shadow writes and
            // enqueued `OP_VK_QUEUE_SUBMIT2`, preventing a concurrent `vkWaitForFences` on an
            // earlier fence from pulling stale pre-flush host bytes over fresh CPU writes!
            mark_submitted_gpu_writes(&dev, &gpu_write_ranges, has_compute_dispatch);
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_queue_submit2(
    queue: vk::Queue,
    submit_count: u32,
    p_submits: *const vk::SubmitInfo2<'_>,
    fence: vk::Fence,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `queue` is a valid dispatchable `IcdQueue`.
        let Some((dev, qf, qi)) = (unsafe { queue_ref_from_vk(queue) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if submit_count == 0 {
            if fence != vk::Fence::null() {
                return submit_batch(&dev, qf, qi, Vec::new(), Vec::new(), Vec::new(), fence);
            }
            return vk::Result::SUCCESS;
        }
        if p_submits.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: Caller supplies `submit_count` entries.
        let submits = unsafe { slice::from_raw_parts(p_submits, submit_count as usize) };
        for (idx, si) in submits.iter().enumerate() {
            let wait_sems =
                if si.wait_semaphore_info_count > 0 && !si.p_wait_semaphore_infos.is_null() {
                    // SAFETY: Caller supplies `wait_semaphore_info_count` entries.
                    unsafe {
                        slice::from_raw_parts(
                            si.p_wait_semaphore_infos,
                            si.wait_semaphore_info_count as usize,
                        )
                    }
                    .iter()
                    .map(|w| SemaphoreSubmitDesc {
                        semaphore_handle: HeliosHandle(w.semaphore.as_raw()),
                        value: w.value,
                        stage_mask: w.stage_mask.as_raw(),
                    })
                    .collect()
                } else {
                    Vec::new()
                };
            let signal_sems =
                if si.signal_semaphore_info_count > 0 && !si.p_signal_semaphore_infos.is_null() {
                    // SAFETY: Caller supplies `signal_semaphore_info_count` entries.
                    unsafe {
                        slice::from_raw_parts(
                            si.p_signal_semaphore_infos,
                            si.signal_semaphore_info_count as usize,
                        )
                    }
                    .iter()
                    .map(|s| SemaphoreSubmitDesc {
                        semaphore_handle: HeliosHandle(s.semaphore.as_raw()),
                        value: s.value,
                        stage_mask: s.stage_mask.as_raw(),
                    })
                    .collect()
                } else {
                    Vec::new()
                };
            let mut cmd_streams = Vec::new();
            let mut gpu_write_ranges = Vec::new();
            let mut has_compute_dispatch = false;
            if si.command_buffer_info_count > 0 && !si.p_command_buffer_infos.is_null() {
                // SAFETY: Caller supplies `command_buffer_info_count` entries.
                let infos = unsafe {
                    slice::from_raw_parts(
                        si.p_command_buffer_infos,
                        si.command_buffer_info_count as usize,
                    )
                };
                for cbi in infos {
                    let raw_cb = cbi.command_buffer.as_raw() as usize as *const IcdCommandBuffer;
                    if !raw_cb.is_null() {
                        let rec = unsafe { &*raw_cb }.recorder.lock();
                        cmd_streams.push(rec.finalized_bytes.clone());
                        gpu_write_ranges.extend_from_slice(&rec.gpu_write_ranges);
                        has_compute_dispatch |= rec.has_compute_dispatch;
                    }
                }
            }
            let batch_fence = if idx + 1 == submits.len() {
                fence
            } else {
                vk::Fence::null()
            };
            let res = submit_batch(
                &dev,
                qf,
                qi,
                wait_sems,
                signal_sems,
                cmd_streams,
                batch_fence,
            );
            if res != vk::Result::SUCCESS {
                return res;
            }
            mark_submitted_gpu_writes(&dev, &gpu_write_ranges, has_compute_dispatch);
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_queue_wait_idle(queue: vk::Queue) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `queue` is a valid dispatchable `IcdQueue`.
        let Some((dev, qf, qi)) = (unsafe { queue_ref_from_vk(queue) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        dev.transport.barrier_all_queues_on(0, dev.context_id);
        let mut w = BinWriter::with_capacity(8);
        w.write_u32(qf);
        w.write_u32(qi);
        match dev.transport.call_sync_on_queue_with_timeout(
            0,
            OP_VK_QUEUE_WAIT_IDLE,
            0,
            dev.context_id,
            w.as_slice(),
            None,
        ) {
            Ok((_, bytes)) => {
                let mut r = BinReader::new(&bytes);
                let vr = VkResultResp::decode(&mut r)
                    .map(|vr| vk::Result::from_raw(vr.vk_result))
                    .unwrap_or(vk::Result::SUCCESS);
                if vr == vk::Result::SUCCESS {
                    sync_mapped_shadows_from_host(&dev, 0);
                }
                vr
            }
            Err(_) => vk::Result::ERROR_DEVICE_LOST,
        }
    })
}

pub(crate) unsafe extern "system" fn vk_device_wait_idle(device: vk::Device) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        dev.transport.barrier_all_queues_on(0, dev.context_id);
        match dev.transport.call_sync_on_queue_with_timeout(
            0,
            OP_VK_DEVICE_WAIT_IDLE,
            0,
            dev.context_id,
            &[],
            None,
        ) {
            Ok((_, bytes)) => {
                let mut r = BinReader::new(&bytes);
                let vr = VkResultResp::decode(&mut r)
                    .map(|vr| vk::Result::from_raw(vr.vk_result))
                    .unwrap_or(vk::Result::SUCCESS);
                if vr == vk::Result::SUCCESS {
                    sync_mapped_shadows_from_host(&dev, 0);
                }
                vr
            }
            Err(_) => vk::Result::ERROR_DEVICE_LOST,
        }
    })
}

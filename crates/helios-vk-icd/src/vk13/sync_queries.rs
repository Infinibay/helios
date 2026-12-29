//! Query pools, events, timeline semaphores, and buffer device address entrypoints.

use super::*;

// ---------------------------------------------------------------------------
// Query Pools, Events, Timeline Semaphores & Buffer Device Address
// ---------------------------------------------------------------------------

pub(crate) unsafe extern "system" fn vk_create_query_pool(
    device: vk::Device,
    p_create_info: *const vk::QueryPoolCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_query_pool: *mut vk::QueryPool,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_query_pool.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let qp_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::QueryPool, |q| dev.transport.consumed_cmd_seq(q)) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };
        let mut w = BinWriter::with_capacity(32);
        CreateQueryPoolReq {
            query_pool_handle: qp_h,
            flags: ci.flags.as_raw(),
            query_type: ci.query_type.as_raw(),
            query_count: ci.query_count,
            pipeline_statistics: ci.pipeline_statistics.as_raw(),
        }
        .encode(&mut w);
        let Ok((q, seq)) =
            dev.transport
                .send_async(OP_VK_CREATE_QUERY_POOL, 0, dev.context_id, w.as_slice())
        else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        dev.handles.lock().stamp_origin(qp_h, q, seq);
        // SAFETY: `p_query_pool` checked non-null above.
        unsafe {
            *p_query_pool = vk::QueryPool::from_raw(qp_h.raw());
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_destroy_query_pool(
    device: vk::Device,
    query_pool: vk::QueryPool,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        destroy_simple_handle(
            device,
            HandleType::QueryPool,
            OP_VK_DESTROY_QUERY_POOL,
            query_pool.as_raw(),
        );
    });
}

pub(crate) unsafe extern "system" fn vk_reset_query_pool(
    device: vk::Device,
    query_pool: vk::QueryPool,
    first_query: u32,
    query_count: u32,
) {
    ffi_guard((), || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        let qp_h = HeliosHandle(query_pool.as_raw());
        let q = dev.transport.select_thread_queue();
        dev.transport.barrier_all_queues_on(q, dev.context_id);
        let mut w = BinWriter::with_capacity(16);
        ResetQueryPoolReq {
            query_pool_handle: qp_h,
            first_query,
            query_count,
        }
        .encode(&mut w);
        if let Ok((q_used, seq)) = dev.transport.send_async_on_queue(
            q,
            OP_VK_RESET_QUERY_POOL,
            0,
            dev.context_id,
            w.as_slice(),
        ) {
            dev.handles.lock().stamp_origin(qp_h, q_used, seq);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_get_query_pool_results(
    device: vk::Device,
    query_pool: vk::QueryPool,
    first_query: u32,
    query_count: u32,
    data_size: usize,
    p_data: *mut c_void,
    stride: vk::DeviceSize,
    flags: vk::QueryResultFlags,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if data_size > 0 && p_data.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let qp_h = HeliosHandle(query_pool.as_raw());
        let q = dev.transport.select_thread_queue();
        dev.transport.barrier_all_queues_on(q, dev.context_id);
        let mut w = BinWriter::with_capacity(40);
        GetQueryPoolResultsReq {
            query_pool_handle: qp_h,
            first_query,
            query_count,
            data_size: data_size as u64,
            stride,
            flags: flags.as_raw(),
        }
        .encode(&mut w);
        let Ok((_, resp_bytes)) = dev.transport.call_sync_on_queue(
            q,
            OP_VK_GET_QUERY_POOL_RESULTS,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let mut r = BinReader::new(&resp_bytes);
        let Ok(resp) = GetQueryPoolResultsResp::decode(&mut r) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let vr = vk::Result::from_raw(resp.vk_result);
        if (vr == vk::Result::SUCCESS || vr == vk::Result::NOT_READY) && !p_data.is_null() {
            let n = data_size.min(resp.data.len());
            // SAFETY: Caller supplies `data_size` writable bytes in `p_data`.
            unsafe {
                ptr::copy_nonoverlapping(resp.data.as_ptr(), p_data.cast::<u8>(), n);
            }
        }
        vr
    })
}

pub(crate) unsafe extern "system" fn vk_create_event(
    device: vk::Device,
    p_create_info: *const vk::EventCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_event: *mut vk::Event,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_event.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let ev_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::Event, |q| dev.transport.consumed_cmd_seq(q)) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };
        let mut w = BinWriter::with_capacity(16);
        CreateEventReq {
            event_handle: ev_h,
            flags: ci.flags.as_raw(),
        }
        .encode(&mut w);
        let Ok((q, seq)) =
            dev.transport
                .send_async(OP_VK_CREATE_EVENT, 0, dev.context_id, w.as_slice())
        else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        dev.handles.lock().stamp_origin(ev_h, q, seq);
        // SAFETY: `p_event` checked non-null above.
        unsafe {
            *p_event = vk::Event::from_raw(ev_h.raw());
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_destroy_event(
    device: vk::Device,
    event: vk::Event,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        destroy_simple_handle(
            device,
            HandleType::Event,
            OP_VK_DESTROY_EVENT,
            event.as_raw(),
        );
    });
}

pub(crate) unsafe extern "system" fn vk_set_event(
    device: vk::Device,
    event: vk::Event,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let ev_h = HeliosHandle(event.as_raw());
        let q = dev.transport.select_thread_queue();
        dev.transport.barrier_all_queues_on(q, dev.context_id);
        let mut w = BinWriter::with_capacity(16);
        SetEventReq { event_handle: ev_h }.encode(&mut w);
        match dev
            .transport
            .send_async_on_queue(q, OP_VK_SET_EVENT, 0, dev.context_id, w.as_slice())
        {
            Ok((q_used, seq)) => {
                dev.handles.lock().stamp_origin(ev_h, q_used, seq);
                vk::Result::SUCCESS
            }
            Err(_) => vk::Result::ERROR_DEVICE_LOST,
        }
    })
}

pub(crate) unsafe extern "system" fn vk_reset_event(
    device: vk::Device,
    event: vk::Event,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let ev_h = HeliosHandle(event.as_raw());
        let q = dev.transport.select_thread_queue();
        dev.transport.barrier_all_queues_on(q, dev.context_id);
        let mut w = BinWriter::with_capacity(16);
        ResetEventReq { event_handle: ev_h }.encode(&mut w);
        match dev.transport.send_async_on_queue(
            q,
            OP_VK_RESET_EVENT,
            0,
            dev.context_id,
            w.as_slice(),
        ) {
            Ok((q_used, seq)) => {
                dev.handles.lock().stamp_origin(ev_h, q_used, seq);
                vk::Result::SUCCESS
            }
            Err(_) => vk::Result::ERROR_DEVICE_LOST,
        }
    })
}

pub(crate) unsafe extern "system" fn vk_get_event_status(
    device: vk::Device,
    event: vk::Event,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let ev_h = HeliosHandle(event.as_raw());
        let q = dev.transport.select_thread_queue();
        dev.transport.barrier_all_queues_on(q, dev.context_id);
        let mut w = BinWriter::with_capacity(16);
        GetEventStatusReq { event_handle: ev_h }.encode(&mut w);
        match dev.transport.call_sync_on_queue(
            q,
            OP_VK_GET_EVENT_STATUS,
            0,
            dev.context_id,
            w.as_slice(),
        ) {
            Ok((_, bytes)) => {
                let mut r = BinReader::new(&bytes);
                let vr = VkResultResp::decode(&mut r)
                    .map(|vr| vk::Result::from_raw(vr.vk_result))
                    .unwrap_or(vk::Result::ERROR_DEVICE_LOST);
                if vr == vk::Result::EVENT_SET {
                    crate::sync_mapped_shadows_from_host(&dev, q);
                }
                vr
            }
            Err(_) => vk::Result::ERROR_DEVICE_LOST,
        }
    })
}

pub(crate) unsafe extern "system" fn vk_signal_semaphore(
    device: vk::Device,
    p_signal_info: *const vk::SemaphoreSignalInfo<'_>,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_signal_info.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_signal_info` checked non-null above.
        let si = unsafe { &*p_signal_info };
        let sh = dev
            .handles
            .lock()
            .resolve_semaphore_host_handle(HeliosHandle(si.semaphore.as_raw()));
        let q = dev.transport.select_thread_queue();
        ensure_deps_on_queue(&dev, q, &[sh]);
        let mut w = BinWriter::with_capacity(24);
        SignalSemaphoreReq {
            semaphore_handle: sh,
            value: si.value,
        }
        .encode(&mut w);
        match dev.transport.call_sync_on_queue(
            q,
            OP_VK_SIGNAL_SEMAPHORE,
            0,
            dev.context_id,
            w.as_slice(),
        ) {
            Ok((_, bytes)) => {
                let mut r = BinReader::new(&bytes);
                VkResultResp::decode(&mut r)
                    .map(|vr| vk::Result::from_raw(vr.vk_result))
                    .unwrap_or(vk::Result::ERROR_DEVICE_LOST)
            }
            Err(_) => vk::Result::ERROR_DEVICE_LOST,
        }
    })
}

pub(crate) unsafe extern "system" fn vk_wait_semaphores(
    device: vk::Device,
    p_wait_info: *const vk::SemaphoreWaitInfo<'_>,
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
        if p_wait_info.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_wait_info` checked non-null above.
        let wi = unsafe { &*p_wait_info };
        let count = wi.semaphore_count as usize;
        if count == 0 {
            return vk::Result::SUCCESS;
        }
        if wi.p_semaphores.is_null() || wi.p_values.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: Caller supplies `semaphore_count` semaphores and values.
        let guest_sems: Vec<HeliosHandle> =
            unsafe { slice::from_raw_parts(wi.p_semaphores, count) }
                .iter()
                .map(|s| HeliosHandle(s.as_raw()))
                .collect();
        let (semaphores, slot_states): (
            Vec<HeliosHandle>,
            Vec<Option<(u16, crate::handles::OriginStamp)>>,
        ) = {
            let h = dev.handles.lock();
            let mut resolved = Vec::with_capacity(guest_sems.len());
            let mut slots = Vec::with_capacity(guest_sems.len());
            for &gs in &guest_sems {
                if let Some((host_h, is_timeline, sync_slot, origin)) = h.semaphore_payload_info(gs)
                {
                    resolved.push(host_h);
                    slots.push(
                        (is_timeline && sync_slot != u16::MAX).then_some((sync_slot, origin)),
                    );
                } else {
                    resolved.push(gs);
                    slots.push(None);
                }
            }
            (resolved, slots)
        };
        let values: Vec<u64> = unsafe { slice::from_raw_parts(wi.p_values, count) }.to_vec();

        // ~15 ns SHM sync_slot local wait for timeline semaphores — NEVER blocks the host SHM
        // queue worker thread, eliminating Vulkan 1.2 wait-before-signal & multithreaded
        // submission deadlocks (e.g. Blender EEVEE background shader compilation).
        let wait_any = wi.flags.contains(vk::SemaphoreWaitFlags::ANY);
        let _sem_fg = crate::transport::flight_recorder::InFlightGuard::enter(
            crate::transport::flight_recorder::KIND_SEMAPHORE_WAIT,
            crate::transport::flight_recorder::STAGE_SEM_SPIN,
            0,
            OP_VK_WAIT_SEMAPHORES,
            count as u64,
            0,
        );
        if dev.transport.is_shm() && slot_states.iter().all(|opt| opt.is_some()) {
            let mut slots: Vec<(u16, crate::handles::OriginStamp, bool)> = slot_states
                .into_iter()
                .flatten()
                .map(|(slot, origin)| (slot, origin, false))
                .collect();
            if let (Some(&(first_slot, _, _)), Some(&first_target)) =
                (slots.first(), values.first())
            {
                _sem_fg.set_extra(
                    ((first_slot as u64) << 48) | (first_target & 0x0000_FFFF_FFFF_FFFF),
                );
            }
            let mut eval_satisfied = || -> (bool, bool) {
                let mut any_ok = false;
                let mut all_ok = true;
                let mut all_consumed = true;
                for ((slot, origin, origin_consumed), &target) in
                    slots.iter_mut().zip(values.iter())
                {
                    if !*origin_consumed {
                        if dev.transport.consumed_cmd_seq(origin.origin_queue) >= origin.origin_seq
                        {
                            *origin_consumed = true;
                        } else {
                            all_ok = false;
                            all_consumed = false;
                            continue;
                        }
                    }
                    let ok = dev
                        .transport
                        .read_sync_slot(*slot)
                        .is_some_and(|cur| cur >= target);
                    any_ok |= ok;
                    all_ok &= ok;
                }
                let ok = if wait_any { any_ok } else { all_ok };
                (ok, all_consumed)
            };
            let (is_ok, mut all_consumed) = eval_satisfied();
            if is_ok {
                if crate::memory::GuestMemoryManager::any_host_shadow_active()
                    && dev.memory.lock().has_pending_gpu_readbacks()
                {
                    let q = dev.transport.select_thread_queue();
                    crate::sync_mapped_shadows_from_host(&dev, q);
                }
                return vk::Result::SUCCESS;
            }
            if timeout == 0 {
                // If any semaphore's prior host-side async command (e.g. `vkCreateSemaphore`
                // initializing `sync_slot = initial_value`, or a queued submit) has not yet been
                // consumed by the host SHM worker, wait for those packets to be consumed before
                // concluding `VK_TIMEOUT` so `timeout == 0` never observes stale/uninitialized slots.
                let mut wait_spins = 0u32;
                while !all_consumed {
                    if dev.transport.is_device_lost() {
                        return vk::Result::ERROR_DEVICE_LOST;
                    }
                    let (ok_now, consumed_now) = eval_satisfied();
                    if ok_now {
                        if crate::memory::GuestMemoryManager::any_host_shadow_active()
                            && dev.memory.lock().has_pending_gpu_readbacks()
                        {
                            let q = dev.transport.select_thread_queue();
                            crate::sync_mapped_shadows_from_host(&dev, q);
                        }
                        return vk::Result::SUCCESS;
                    }
                    all_consumed = consumed_now;
                    if !all_consumed {
                        wait_spins = wait_spins.wrapping_add(1);
                        if wait_spins < 64 {
                            std::hint::spin_loop();
                        } else {
                            std::thread::yield_now();
                        }
                    }
                }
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
            let mut in_spin_phase = spin_deadline.is_some();
            let mut spin_iters = 0u32;
            let mut yields = 0u32;
            let mut sleep_us = 100u64;
            loop {
                if dev.transport.is_device_lost() {
                    return vk::Result::ERROR_DEVICE_LOST;
                }
                if eval_satisfied().0 {
                    if crate::memory::GuestMemoryManager::any_host_shadow_active()
                        && dev.memory.lock().has_pending_gpu_readbacks()
                    {
                        let q = dev.transport.select_thread_queue();
                        crate::sync_mapped_shadows_from_host(&dev, q);
                    }
                    return vk::Result::SUCCESS;
                }
                if in_spin_phase {
                    spin_iters = spin_iters.wrapping_add(1);
                    if (spin_iters & 15) != 0 {
                        std::hint::spin_loop();
                        continue;
                    }
                    let now = Instant::now();
                    if let Some(dl) = total_deadline {
                        if now >= dl {
                            return vk::Result::TIMEOUT;
                        }
                    }
                    if spin_deadline.is_some_and(|sd| now < sd) {
                        std::hint::spin_loop();
                        continue;
                    }
                    in_spin_phase = false;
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
                    let capped =
                        total_deadline.map_or(nap, |dl| nap.min(dl.saturating_duration_since(now)));
                    if !capped.is_zero() {
                        sleep_high_res(capped);
                    }
                    sleep_us = (sleep_us * 2).min(500);
                }
            }
        }

        let q = dev.transport.select_thread_queue();
        ensure_deps_on_queue(&dev, q, &semaphores);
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
            let req = WaitSemaphoresReq {
                flags: wi.flags.as_raw(),
                semaphores: semaphores.clone(),
                values: values.clone(),
                timeout_ns: slice_ns,
            };
            let mut w = BinWriter::with_capacity(32 + count * 16);
            if req.encode(&mut w).is_err() {
                return vk::Result::ERROR_INITIALIZATION_FAILED;
            }
            match dev.transport.call_sync_on_queue_with_timeout(
                q,
                OP_VK_WAIT_SEMAPHORES,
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
                        if crate::memory::GuestMemoryManager::any_host_shadow_active()
                            && dev.memory.lock().has_pending_gpu_readbacks()
                        {
                            crate::sync_mapped_shadows_from_host(&dev, q);
                        }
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

pub(crate) unsafe extern "system" fn vk_get_buffer_device_address(
    device: vk::Device,
    p_info: *const vk::BufferDeviceAddressInfo<'_>,
) -> vk::DeviceAddress {
    ffi_guard(0, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return 0;
        };
        if p_info.is_null() {
            return 0;
        }
        // SAFETY: `p_info` checked non-null above.
        let info = unsafe { &*p_info };
        let buf_h = HeliosHandle(info.buffer.as_raw());
        if let Some(addr) = dev
            .handles
            .lock()
            .buffers
            .get(&buf_h.raw())
            .and_then(|m| m.cached_device_address)
        {
            return addr;
        }
        let q = dev.transport.select_thread_queue();
        ensure_deps_on_queue(&dev, q, &[buf_h]);
        let mut w = BinWriter::with_capacity(16);
        GetBufferDeviceAddressReq {
            buffer_handle: buf_h,
        }
        .encode(&mut w);
        let Ok((_, resp_bytes)) = dev.transport.call_sync_on_queue(
            q,
            OP_VK_GET_BUFFER_DEVICE_ADDRESS,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            return 0;
        };
        let mut r = BinReader::new(&resp_bytes);
        if let Ok(resp) = GetBufferDeviceAddressResp::decode(&mut r) {
            if resp.vk_result == 0 && resp.device_address != 0 {
                if let Some(meta) = dev.handles.lock().buffers.get_mut(&buf_h.raw()) {
                    meta.cached_device_address = Some(resp.device_address);
                }
                return resp.device_address;
            }
        }
        0
    })
}

pub(crate) unsafe extern "system" fn vk_get_buffer_opaque_capture_address(
    device: vk::Device,
    p_info: *const vk::BufferDeviceAddressInfo<'_>,
) -> u64 {
    ffi_guard(0, || {
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return 0;
        };
        if p_info.is_null() {
            return 0;
        }
        // SAFETY: `p_info` checked non-null above.
        let buf_h = HeliosHandle(unsafe { (*p_info).buffer.as_raw() });
        let q = dev.transport.select_thread_queue();
        ensure_deps_on_queue(&dev, q, &[buf_h]);
        let mut w = BinWriter::with_capacity(16);
        GetBufferDeviceAddressReq {
            buffer_handle: buf_h,
        }
        .encode(&mut w);
        let Ok((_, resp_bytes)) = dev.transport.call_sync_on_queue(
            q,
            OP_VK_GET_BUFFER_OPAQUE_CAPTURE_ADDRESS,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            return 0;
        };
        let mut r = BinReader::new(&resp_bytes);
        GetBufferDeviceAddressResp::decode(&mut r)
            .ok()
            .filter(|resp| resp.vk_result == 0)
            .map_or(0, |resp| resp.device_address)
    })
}

pub(crate) unsafe extern "system" fn vk_get_device_memory_opaque_capture_address(
    device: vk::Device,
    p_info: *const vk::DeviceMemoryOpaqueCaptureAddressInfo<'_>,
) -> u64 {
    ffi_guard(0, || {
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return 0;
        };
        if p_info.is_null() {
            return 0;
        }
        // SAFETY: `p_info` checked non-null above.
        let mem_h = HeliosHandle(unsafe { (*p_info).memory.as_raw() });
        let q = dev.transport.select_thread_queue();
        ensure_deps_on_queue(&dev, q, &[mem_h]);
        let mut w = BinWriter::with_capacity(16);
        DestroyHandleReq { handle: mem_h }.encode(&mut w);
        let Ok((_, resp_bytes)) = dev.transport.call_sync_on_queue(
            q,
            OP_VK_GET_DEVICE_MEMORY_OPAQUE_CAPTURE_ADDRESS,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            return 0;
        };
        let mut r = BinReader::new(&resp_bytes);
        GetBufferDeviceAddressResp::decode(&mut r)
            .ok()
            .filter(|resp| resp.vk_result == 0)
            .map_or(0, |resp| resp.device_address)
    })
}

//! Swapchain image acquisition, presentation (`vkQueuePresentKHR`), and `GOOGLE_display_timing`.

use super::pixels::*;
use super::swapchain::*;
use super::*;

/// Queries live XCB / Win32 window dimensions to detect resize (`SUBOPTIMAL_KHR`) or
/// minimized 0x0 windows (`ERROR_OUT_OF_DATE_KHR`).
pub(super) fn check_surface_resize(
    target: &SurfaceTarget,
    sc_width: u32,
    sc_height: u32,
) -> Option<vk::Result> {
    let ext = match *target {
        SurfaceTarget::Headless => None,
        #[cfg(target_os = "linux")]
        SurfaceTarget::Wayland { .. } => None,
        #[cfg(target_os = "linux")]
        SurfaceTarget::Xcb { connection, window } => {
            linux_xcb::query_window_extent(connection, window)
        }
        #[cfg(target_os = "windows")]
        SurfaceTarget::Win32 { hwnd } => win32::query_window_extent(hwnd),
    }?;
    if ext.width == 0 || ext.height == 0 {
        Some(vk::Result::ERROR_OUT_OF_DATE_KHR)
    } else if ext.width != sc_width || ext.height != sc_height {
        Some(vk::Result::SUBOPTIMAL_KHR)
    } else {
        None
    }
}

pub(super) fn acquire_next_image_impl(
    dev: &Arc<IcdDeviceInner>,
    swapchain: vk::SwapchainKHR,
    timeout: u64,
    semaphore: vk::Semaphore,
    fence: vk::Fence,
    p_image_index: *mut u32,
) -> vk::Result {
    if p_image_index.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    if dev.transport.is_device_lost() {
        return vk::Result::ERROR_DEVICE_LOST;
    }
    let Some(sc) = get_swapchain(swapchain) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };

    let resize_status = check_surface_resize(&sc.target, sc.width, sc.height);
    if resize_status == Some(vk::Result::ERROR_OUT_OF_DATE_KHR) {
        return vk::Result::ERROR_OUT_OF_DATE_KHR;
    }

    let deadline = if timeout == u64::MAX {
        None
    } else {
        Instant::now().checked_add(Duration::from_nanos(timeout))
    };
    let timeout_is_zero = timeout == 0;

    let image_index = if dev.transport.is_shm() {
        loop {
            if dev.transport.is_device_lost() {
                return vk::Result::ERROR_DEVICE_LOST;
            }
            let timeline_counter = dev
                .transport
                .read_sync_slot(sc.timeline_sync_slot)
                .unwrap_or(u64::MAX);
            let tel = dev.transport.live_present_telemetry().unwrap_or_default();
            let vrr = (tel.pacing_flags & PACING_FLAG_CLIENT_VRR_ENABLED) != 0;
            let decision = sc.pacer.lock().poll_acquire(
                Instant::now(),
                deadline,
                timeout_is_zero,
                timeline_counter,
                tel.target_refresh_mhz,
                tel.encoder_queue_depth,
                tel.last_encode_us,
                tel.pacing_phase_offset_ns,
                vrr,
            );
            match decision {
                AcquireDecision::Ready { image_index } => break image_index,
                AcquireDecision::NotReady => return vk::Result::NOT_READY,
                AcquireDecision::TimedOut => return vk::Result::TIMEOUT,
                AcquireDecision::Wait { sleep_hint } => {
                    if sleep_hint <= Duration::from_micros(100) {
                        std::hint::spin_loop();
                    } else {
                        let nap = sleep_hint
                            .saturating_sub(Duration::from_micros(150))
                            .max(Duration::from_micros(250))
                            .min(Duration::from_millis(16));
                        std::thread::sleep(nap);
                    }
                }
            }
        }
    } else {
        // Non-SHM stream fallback: pick next unacquired cursor round-robin and sync with host.
        let mut p = sc.pacer.lock();
        let mut found = None;
        for step in 0..p.image_count {
            let idx = (p.next_cursor + step) % p.image_count;
            if !p.slot_acquired[idx] {
                found = Some(idx);
                break;
            }
        }
        let Some(idx) = found else {
            return if timeout_is_zero {
                vk::Result::NOT_READY
            } else {
                vk::Result::TIMEOUT
            };
        };
        p.slot_acquired[idx] = true;
        p.next_cursor = (idx + 1) % p.image_count;
        idx as u32
    };

    // Retrieve monotonic `fence_epoch` for `fence` (prevents async `vkResetFences` ABA).
    let sem_h = HeliosHandle(semaphore.as_raw());
    let fence_h = HeliosHandle(fence.as_raw());
    let fence_epoch = if !fence_h.is_null() {
        dev.handles
            .lock()
            .fences
            .get(&fence_h.raw())
            .map(|f| f.expected_epoch)
            .unwrap_or(1)
    } else {
        0
    };

    let req = WsiAcquireSyncReq {
        swapchain_handle: sc.swapchain_handle,
        image_index,
        semaphore_handle: sem_h,
        fence_handle: fence_h,
        fence_epoch,
    };
    let mut w = BinWriter::with_capacity(64);
    req.encode(&mut w);

    let q = dev.transport.select_thread_queue();
    crate::vk13::ensure_deps_on_queue(dev, q, &[sc.swapchain_handle, sem_h, fence_h]);

    if dev.transport.is_shm() {
        let Ok((q_acq, seq_acq)) = dev.transport.send_async_on_queue(
            q,
            OP_WSI_ACQUIRE_SYNC,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            sc.pacer.lock().slot_acquired[(image_index as usize) % sc.image_handles.len().max(1)] =
                false;
            return vk::Result::ERROR_DEVICE_LOST;
        };
        // CRITICAL (Spec 04 §5.2): Stamp `(origin_queue, origin_seq)` on acquire sync handles
        // so cross-queue `vkQueueSubmit` / `vkWaitForFences` prepends `OP_CTRL_WAIT_QUEUE_SEQ`.
        let mut h = dev.handles.lock();
        h.stamp_origin(sem_h, q_acq, seq_acq);
        h.stamp_origin(fence_h, q_acq, seq_acq);
    } else {
        let Ok((_, resp_bytes)) = dev.transport.call_sync_on_queue(
            q,
            OP_WSI_ACQUIRE_SYNC,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            sc.pacer.lock().slot_acquired[(image_index as usize) % sc.image_handles.len().max(1)] =
                false;
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let mut r = BinReader::new(&resp_bytes);
        if let Ok(vr) = VkResultResp::decode(&mut r) {
            let res = vk::Result::from_raw(vr.vk_result);
            if res != vk::Result::SUCCESS {
                sc.pacer.lock().slot_acquired
                    [(image_index as usize) % sc.image_handles.len().max(1)] = false;
                return res;
            }
        }
    }

    // SAFETY: `p_image_index` checked non-null above.
    unsafe {
        *p_image_index = image_index;
    }
    resize_status.unwrap_or(vk::Result::SUCCESS)
}

pub(crate) unsafe extern "system" fn vk_acquire_next_image_khr(
    device: vk::Device,
    swapchain: vk::SwapchainKHR,
    timeout: u64,
    semaphore: vk::Semaphore,
    fence: vk::Fence,
    p_image_index: *mut u32,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        acquire_next_image_impl(&dev, swapchain, timeout, semaphore, fence, p_image_index)
    })
}

pub(crate) unsafe extern "system" fn vk_acquire_next_image2_khr(
    device: vk::Device,
    p_acquire_info: *const vk::AcquireNextImageInfoKHR<'_>,
    p_image_index: *mut u32,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_acquire_info.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_acquire_info` checked non-null above.
        let info = unsafe { &*p_acquire_info };
        acquire_next_image_impl(
            &dev,
            info.swapchain,
            info.timeout,
            info.semaphore,
            info.fence,
            p_image_index,
        )
    })
}

fn should_promote_to_direct(sc: &IcdSwapchain) -> bool {
    match sc.policy {
        PresentPolicy::Direct => true,
        PresentPolicy::Readback | PresentPolicy::Tcp => false,
        PresentPolicy::Hybrid => {
            let wants_direct = match sc.target {
                SurfaceTarget::Headless => true,
                #[cfg(target_os = "windows")]
                SurfaceTarget::Win32 { hwnd } => win32::is_window_fullscreen(hwnd),
                #[cfg(target_os = "linux")]
                SurfaceTarget::Xcb { .. } | SurfaceTarget::Wayland { .. } => false,
            };
            sc.hybrid.lock().update(wants_direct)
        }
    }
}

pub(crate) unsafe extern "system" fn vk_queue_present_khr(
    queue: vk::Queue,
    p_present_info: *const vk::PresentInfoKHR<'_>,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `queue` is a valid dispatchable `IcdQueue`.
        let Some((dev, qf, qi)) = (unsafe { queue_ref_from_vk(queue) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if dev.transport.is_device_lost() {
            return vk::Result::ERROR_DEVICE_LOST;
        }
        if p_present_info.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_present_info` checked non-null above.
        let info = unsafe { &*p_present_info };
        if info.swapchain_count == 0 {
            return vk::Result::SUCCESS;
        }
        if info.p_swapchains.is_null() || info.p_image_indices.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }

        let count = info.swapchain_count as usize;
        // SAFETY: Caller guarantees `swapchain_count` elements in `p_swapchains` & `p_image_indices`.
        let swapchains = unsafe { slice::from_raw_parts(info.p_swapchains, count) };
        let image_indices = unsafe { slice::from_raw_parts(info.p_image_indices, count) };
        let mut wait_semaphores: Vec<HeliosHandle> = if info.wait_semaphore_count > 0
            && !info.p_wait_semaphores.is_null()
        {
            // SAFETY: Caller guarantees `wait_semaphore_count` elements.
            unsafe {
                slice::from_raw_parts(info.p_wait_semaphores, info.wait_semaphore_count as usize)
            }
            .iter()
            .map(|s| HeliosHandle(s.as_raw()))
            .collect()
        } else {
            Vec::new()
        };

        // Extract optional `VkPresentIdKHR` from `pNext` chain.
        // SAFETY: `info.p_next` is a valid Vulkan pNext chain.
        let present_ids: &[u64] = unsafe {
            find_pnext_const::<vk::PresentIdKHR<'_>>(info.p_next, vk::StructureType::PRESENT_ID_KHR)
                .and_then(|pid| {
                    if pid.swapchain_count as usize >= count && !pid.p_present_ids.is_null() {
                        Some(slice::from_raw_parts(pid.p_present_ids, count))
                    } else {
                        None
                    }
                })
                .unwrap_or(&[])
        };

        let mut overall = vk::Result::SUCCESS;
        let q = dev.transport.select_thread_queue();
        let now_ns = dev.elapsed_ns();

        // Enforce cross-queue causal ordering for any wait semaphore created/signaled on another queue
        // without holding `dev.handles.lock()` across transport calls!
        crate::vk13::ensure_deps_on_queue(&dev, q, &wait_semaphores);

        for i in 0..count {
            let sems = if i == 0 {
                std::mem::take(&mut wait_semaphores)
            } else {
                Vec::new()
            };
            let present_id = present_ids.get(i).copied().unwrap_or(0);
            let res = match get_swapchain(swapchains[i]) {
                None => vk::Result::ERROR_INITIALIZATION_FAILED,
                Some(sc) => {
                    let resize_status = check_surface_resize(&sc.target, sc.width, sc.height);
                    crate::vk13::ensure_deps_on_queue(&dev, q, &[sc.swapchain_handle]);
                    let promote_direct = should_promote_to_direct(&sc);
                    let (mode, readback_buf) = if promote_direct {
                        (PresentMode::DirectZeroCopy, HeliosHandle::NULL)
                    } else if let Some(ref rb) = sc.readback_shm {
                        (PresentMode::ReadbackShm, rb.buffer_handle)
                    } else {
                        (PresentMode::ReadbackStream, HeliosHandle::NULL)
                    };

                    let req = WsiPresentReq {
                        swapchain_handle: sc.swapchain_handle,
                        queue_family_index: qf,
                        queue_index: qi,
                        image_index: image_indices[i],
                        mode,
                        flags: 0,
                        present_id,
                        guest_submit_ns: now_ns,
                        readback_buffer_handle: readback_buf,
                        wait_semaphores: sems,
                    };
                    let mut w = BinWriter::with_capacity(128);
                    let t_pres = if crate::helios_profile_enabled() {
                        Some(Instant::now())
                    } else {
                        None
                    };
                    let present_res = if req.encode(&mut w).is_err() {
                        vk::Result::ERROR_INITIALIZATION_FAILED
                    } else if mode == PresentMode::DirectZeroCopy && dev.transport.is_shm() {
                        // Class B Fire-and-Forget (0 round-trips, FLAG_END_OF_FRAME)!
                        match dev.transport.send_async_on_queue(
                            q,
                            OP_WSI_PRESENT,
                            FLAG_END_OF_FRAME,
                            dev.context_id,
                            w.as_slice(),
                        ) {
                            Ok(_) => {
                                sc.pacer.lock().record_present(
                                    image_indices[i],
                                    present_id as u32,
                                    now_ns,
                                );
                                vk::Result::SUCCESS
                            }
                            Err(_) => vk::Result::ERROR_DEVICE_LOST,
                        }
                    } else {
                        // Class C Explicit Sync (ReadbackShm / ReadbackStream / non-SHM Direct).
                        match dev.transport.call_sync_on_queue(
                            q,
                            OP_WSI_PRESENT,
                            FLAG_END_OF_FRAME,
                            dev.context_id,
                            w.as_slice(),
                        ) {
                            Ok((_, resp_bytes)) => {
                                let rpc_ms = t_pres.map(|s| s.elapsed().as_secs_f64() * 1000.0);
                                let t_local = if crate::helios_profile_enabled() {
                                    Some(Instant::now())
                                } else {
                                    None
                                };
                                let mut r = BinReader::new(&resp_bytes);
                                match WsiPresentResp::decode(&mut r) {
                                    Ok(resp) => {
                                        let rcode = vk::Result::from_raw(resp.vk_result);
                                        if rcode != vk::Result::SUCCESS {
                                            rcode
                                        } else {
                                            sc.pacer.lock().record_present(
                                                image_indices[i],
                                                present_id as u32,
                                                now_ns,
                                            );
                                            let stride = if resp.stride > 0 {
                                                resp.stride
                                            } else {
                                                sc.width.saturating_mul(4)
                                            };
                                            let local_res = match mode {
                                                PresentMode::DirectZeroCopy => vk::Result::SUCCESS,
                                                PresentMode::ReadbackShm => {
                                                    if let Some(ref rb) = sc.readback_shm {
                                                        // Validate & obtain raw SHM pointer under `dev.memory.lock()`,
                                                        // then DROP `dev.memory.lock()` BEFORE calling into Wayland/Win32 IPC!
                                                        let raw_ptr_opt = {
                                                            let mem = dev.memory.lock();
                                                            // SAFETY: Sync `OP_WSI_PRESENT` reply guarantees host
                                                            // `vkCmdCopyImageToBuffer` finished writing `rb`.
                                                            unsafe {
                                                                mem.coherent_shm_read_ptr(
                                                                    rb.memory_handle,
                                                                    0,
                                                                    rb.byte_len,
                                                                )
                                                            }
                                                        };
                                                        let direct_res =
                                                            raw_ptr_opt.and_then(|src_ptr| {
                                                                // SAFETY: `sc` owns `rb.memory_handle` for this call and SHM BAR2 stays mapped.
                                                                unsafe {
                                                                    sc.presenter
                                                                        .lock()
                                                                        .present_from_raw_ptr(
                                                                            sc.width,
                                                                            sc.height,
                                                                            stride,
                                                                            sc.vk_format,
                                                                            src_ptr,
                                                                            rb.byte_len,
                                                                        )
                                                                }
                                                            });
                                                        if let Some(res) = direct_res {
                                                            res
                                                        } else {
                                                            let mut staging =
                                                                sc.readback_staging.lock();
                                                            if staging.len() != rb.byte_len {
                                                                staging.resize(rb.byte_len, 0);
                                                            }
                                                            let copied = {
                                                                let mem = dev.memory.lock();
                                                                // SAFETY: Sync `OP_WSI_PRESENT` reply guarantees host
                                                                // `vkCmdCopyImageToBuffer` finished writing `rb`.
                                                                unsafe {
                                                                    mem.copy_from_coherent_shm(
                                                                        rb.memory_handle,
                                                                        0,
                                                                        &mut staging,
                                                                    )
                                                                }
                                                            };
                                                            if copied {
                                                                sc.presenter.lock().present(
                                                                    sc.width,
                                                                    sc.height,
                                                                    stride,
                                                                    sc.vk_format,
                                                                    &staging,
                                                                )
                                                            } else {
                                                                vk::Result::ERROR_SURFACE_LOST_KHR
                                                            }
                                                        }
                                                    } else {
                                                        vk::Result::SUCCESS
                                                    }
                                                }
                                                PresentMode::ReadbackStream => {
                                                    sc.presenter.lock().present(
                                                        resp.width,
                                                        resp.height,
                                                        stride,
                                                        sc.vk_format,
                                                        &resp.stream_pixels,
                                                    )
                                                }
                                            };
                                            if let (Some(rm), Some(tl)) = (rpc_ms, t_local) {
                                                eprintln!(
                                                    "[HELIOS_PROFILE] present_split fmt={} rgba={} rpc={:.1}ms local={:.1}ms",
                                                    sc.vk_format,
                                                    is_rgba_format(sc.vk_format),
                                                    rm,
                                                    tl.elapsed().as_secs_f64() * 1000.0
                                                );
                                            }
                                            local_res
                                        }
                                    }
                                    Err(_) => vk::Result::ERROR_DEVICE_LOST,
                                }
                            }
                            Err(_) => vk::Result::ERROR_DEVICE_LOST,
                        }
                    };
                    if let Some(start) = t_pres {
                        eprintln!(
                            "[HELIOS_PROFILE] present mode={:?} {}x{} res={:?} dt={:.1}ms",
                            mode,
                            sc.width,
                            sc.height,
                            present_res,
                            start.elapsed().as_secs_f64() * 1000.0
                        );
                    }
                    if present_res == vk::Result::SUCCESS {
                        resize_status.unwrap_or(vk::Result::SUCCESS)
                    } else {
                        present_res
                    }
                }
            };

            if !info.p_results.is_null() {
                // SAFETY: Caller guarantees `p_results` has `swapchain_count` entries.
                unsafe {
                    *info.p_results.add(i) = res;
                }
            }
            if (overall == vk::Result::SUCCESS && res != vk::Result::SUCCESS)
                || (overall == vk::Result::SUBOPTIMAL_KHR && res.as_raw() < 0)
            {
                overall = res;
            }
        }

        overall
    })
}

pub(crate) unsafe extern "system" fn vk_wait_for_present_khr(
    device: vk::Device,
    swapchain: vk::SwapchainKHR,
    present_id: u64,
    timeout: u64,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let Some(sc) = get_swapchain(swapchain) else {
            return vk::Result::ERROR_SURFACE_LOST_KHR;
        };
        if dev.transport.is_shm() && sc.present_id_sync_slot != u16::MAX {
            // Zero-RTT local wait on per-swapchain `present_id_sync_slot` (zero aliasing!).
            let deadline = if timeout == u64::MAX {
                None
            } else {
                Instant::now().checked_add(Duration::from_nanos(timeout))
            };
            loop {
                if dev.transport.is_device_lost() {
                    return vk::Result::ERROR_DEVICE_LOST;
                }
                let done = dev
                    .transport
                    .read_sync_slot(sc.present_id_sync_slot)
                    .unwrap_or(u64::MAX);
                if done >= present_id {
                    return vk::Result::SUCCESS;
                }
                if let Some(dl) = deadline {
                    if Instant::now() >= dl {
                        return vk::Result::TIMEOUT;
                    }
                }
                std::thread::sleep(Duration::from_micros(250));
            }
        } else {
            let mut w = BinWriter::with_capacity(32);
            WsiWaitForPresentReq {
                swapchain_handle: sc.swapchain_handle,
                present_id,
                timeout_ns: timeout,
            }
            .encode(&mut w);
            let q = dev.transport.select_thread_queue();
            let rpc_timeout = if timeout == u64::MAX {
                None
            } else {
                Some(Duration::from_nanos(timeout).saturating_add(Duration::from_secs(5)))
            };
            match dev.transport.call_sync_on_queue_with_timeout(
                q,
                OP_WSI_WAIT_FOR_PRESENT,
                0,
                dev.context_id,
                w.as_slice(),
                rpc_timeout,
            ) {
                Ok((_, bytes)) => {
                    let mut r = BinReader::new(&bytes);
                    VkResultResp::decode(&mut r)
                        .map(|vr| vk::Result::from_raw(vr.vk_result))
                        .unwrap_or(vk::Result::ERROR_DEVICE_LOST)
                }
                Err(_) => vk::Result::ERROR_DEVICE_LOST,
            }
        }
    })
}

pub(crate) unsafe extern "system" fn vk_get_refresh_cycle_duration_google(
    device: vk::Device,
    swapchain: vk::SwapchainKHR,
    p_display_timing_properties: *mut vk::RefreshCycleDurationGOOGLE,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_display_timing_properties.is_null() || get_swapchain(swapchain).is_none() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let mhz = dev
            .transport
            .live_present_telemetry()
            .map(|t| t.target_refresh_mhz)
            .filter(|&m| m > 0)
            .unwrap_or(60_000);
        // SAFETY: `p_display_timing_properties` checked non-null above.
        unsafe {
            *p_display_timing_properties = vk::RefreshCycleDurationGOOGLE {
                refresh_duration: 1_000_000_000_000u64 / (mhz as u64),
            };
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_get_past_presentation_timing_google(
    _device: vk::Device,
    swapchain: vk::SwapchainKHR,
    p_presentation_timing_count: *mut u32,
    p_presentation_timings: *mut vk::PastPresentationTimingGOOGLE,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        let Some(sc) = get_swapchain(swapchain) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        if p_presentation_timing_count.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let mut pacer = sc.pacer.lock();
        if p_presentation_timings.is_null() {
            // SAFETY: `p_presentation_timing_count` checked non-null above.
            unsafe {
                *p_presentation_timing_count = pacer.past_timings.len() as u32;
            }
            return vk::Result::SUCCESS;
        }
        // SAFETY: Caller supplies capacity `*p_presentation_timing_count`.
        let cap = unsafe { *p_presentation_timing_count } as usize;
        let to_copy = cap.min(pacer.past_timings.len());
        for i in 0..to_copy {
            if let Some(item) = pacer.past_timings.pop_front() {
                // SAFETY: `i < cap`, caller supplies `cap` output slots.
                unsafe {
                    *p_presentation_timings.add(i) = item;
                }
            }
        }
        unsafe {
            *p_presentation_timing_count = to_copy as u32;
        }
        if !pacer.past_timings.is_empty() {
            vk::Result::INCOMPLETE
        } else {
            vk::Result::SUCCESS
        }
    })
}

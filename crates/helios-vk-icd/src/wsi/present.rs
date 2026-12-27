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
    let _acq_fg = crate::transport::flight_recorder::InFlightGuard::enter(
        crate::transport::flight_recorder::KIND_ACQUIRE_IMAGE,
        crate::transport::flight_recorder::STAGE_ACQUIRE_SPIN,
        0,
        helios_proto::opcodes::OP_WSI_ACQUIRE_SYNC,
        0,
        (sc.timeline_sync_slot as u64) << 48,
    );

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
                        crate::vk13::sleep_high_res(nap);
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

    // Retrieve monotonic `fence_epoch` for `fence` (prevents async `vkResetFences` ABA)
    // and resolve any `VK_KHR_external_semaphore_win32` alias on `semaphore`.
    let raw_sem_h = HeliosHandle(semaphore.as_raw());
    let sem_h = if !raw_sem_h.is_null() {
        dev.handles.lock().resolve_semaphore_host_handle(raw_sem_h)
    } else {
        raw_sem_h
    };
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

    if !sem_h.is_null() || !fence_h.is_null() {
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

        // Send fire-and-forget on BOTH SHM and FIFO stream transports: preserves strict causal
        // ordering before any subsequent `OP_VK_QUEUE_SUBMIT2` / `OP_VK_WAIT_FOR_FENCES` while
        // eliminating a full sync `AF_VSOCK` round-trip on every `vkAcquireNextImageKHR`!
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

pub(super) fn evaluate_hybrid_promote(
    policy: PresentPolicy,
    is_headless: bool,
    direct_present_capable: bool,
    wants_direct: bool,
    hybrid: &mut HybridPromoteState,
) -> bool {
    match policy {
        PresentPolicy::Direct => true,
        PresentPolicy::Readback | PresentPolicy::Tcp => false,
        PresentPolicy::Hybrid => {
            if is_headless {
                return hybrid.update(true);
            }
            // Never promote a real OS window (Win32 / Wayland / XCB) to DirectZeroCopy unless
            // the host swapchain exported its images to a live HPRS compositor/encoder; otherwise
            // guest stops GDI/Wayland presentation and fullscreen games go black (Bug #B).
            if !direct_present_capable {
                return false;
            }
            hybrid.update(wants_direct)
        }
    }
}

/// Evaluates `Hybrid` promotion/demotion, returning `(promote_direct, demoted_from_direct)`.
pub(super) fn evaluate_hybrid_transition(
    policy: PresentPolicy,
    is_headless: bool,
    direct_present_capable: bool,
    wants_direct: bool,
    hybrid: &mut HybridPromoteState,
) -> (bool, bool) {
    let prev = hybrid.currently_direct;
    let next = evaluate_hybrid_promote(
        policy,
        is_headless,
        direct_present_capable,
        wants_direct,
        hybrid,
    );
    (next, prev && !next)
}

fn should_promote_to_direct(sc: &IcdSwapchain) -> (bool, bool) {
    let is_headless = matches!(sc.target, SurfaceTarget::Headless);
    let wants_direct =
        if !is_headless && sc.policy == PresentPolicy::Hybrid && sc.direct_present_capable {
            match sc.target {
                SurfaceTarget::Headless => true,
                #[cfg(target_os = "windows")]
                SurfaceTarget::Win32 { hwnd } => win32::is_window_fullscreen(hwnd),
                #[cfg(target_os = "linux")]
                SurfaceTarget::Xcb { .. } | SurfaceTarget::Wayland { .. } => false,
            }
        } else {
            is_headless
        };
    let mut hybrid = sc.hybrid.lock();
    evaluate_hybrid_transition(
        sc.policy,
        is_headless,
        sc.direct_present_capable,
        wants_direct,
        &mut hybrid,
    )
}

#[cfg(target_os = "windows")]
fn sync_win32_cursor_for_direct(dev: &IcdDeviceInner, q: u16, sc: &IcdSwapchain) {
    let update = {
        let mut last = sc.last_cursor.lock();
        win32::capture_win32_cursor_if_changed(&mut last)
    };
    let Some(cur) = update else {
        return;
    };
    let req = WsiSetCursorReq {
        swapchain_handle: sc.swapchain_handle,
        visible: cur.visible,
        width: cur.width,
        height: cur.height,
        hotspot_x: cur.hotspot_x,
        hotspot_y: cur.hotspot_y,
        rgba: cur.rgba,
    };
    let mut w = BinWriter::with_capacity(32 + req.rgba.len());
    if req.encode(&mut w).is_ok() {
        let _ =
            dev.transport
                .send_async_on_queue(q, OP_WSI_SET_CURSOR, 0, dev.context_id, w.as_slice());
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
            let raw_sems = unsafe {
                slice::from_raw_parts(info.p_wait_semaphores, info.wait_semaphore_count as usize)
            };
            let h = dev.handles.lock();
            raw_sems
                .iter()
                .map(|s| h.resolve_semaphore_host_handle(HeliosHandle(s.as_raw())))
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
        let _present_fg = crate::transport::flight_recorder::InFlightGuard::enter(
            crate::transport::flight_recorder::KIND_PRESENT,
            crate::transport::flight_recorder::STAGE_PRESENT,
            q,
            helios_proto::opcodes::OP_WSI_PRESENT,
            count as u64,
            0,
        );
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
                    let (promote_direct, demoted_from_direct) = should_promote_to_direct(&sc);
                    if demoted_from_direct {
                        // Force a full-frame Win32 DIB refresh when demoting back from HPRS so
                        // stale pre-fullscreen DIB pixels never flash (`#106` Gap #7).
                        sc.presenter.lock().invalidate_for_full_frame();
                        #[cfg(target_os = "windows")]
                        {
                            *sc.last_cursor.lock() = None;
                        }
                    }
                    let demote_flag = if demoted_from_direct {
                        PRESENT_FLAG_DEMOTE_DESKTOP
                    } else {
                        0
                    };
                    let mode = if promote_direct {
                        PresentMode::DirectZeroCopy
                    } else if !sc.readback_shm_slots.is_empty() {
                        PresentMode::ReadbackShm
                    } else {
                        PresentMode::ReadbackStream
                    };

                    #[cfg(target_os = "windows")]
                    if mode == PresentMode::DirectZeroCopy
                        && matches!(sc.target, SurfaceTarget::Win32 { .. })
                    {
                        sync_win32_cursor_for_direct(&dev, q, &sc);
                    }

                    let needs_full = mode == PresentMode::ReadbackShm
                        && (demoted_from_direct || sc.presenter.lock().needs_full_frame());
                    let cached_wb = dev.transport.is_shm_cached_wb();
                    let use_async_readback = mode == PresentMode::ReadbackShm
                        && dev.transport.is_shm()
                        && cached_wb
                        && sc.readback_shm_slots.len() >= 2
                        && sc.timeline_sync_slot != u16::MAX
                        && !needs_full;

                    let t_pres = if crate::helios_profile_enabled() {
                        Some(Instant::now())
                    } else {
                        None
                    };
                    let present_res = if mode == PresentMode::DirectZeroCopy
                        && dev.transport.is_shm()
                    {
                        sc.drain_pending_readback(&dev, false, Duration::from_secs(2));
                        crate::vk13::ensure_deps_on_queue(&dev, q, &[sc.swapchain_handle]);
                        let req = WsiPresentReq {
                            swapchain_handle: sc.swapchain_handle,
                            queue_family_index: qf,
                            queue_index: qi,
                            image_index: image_indices[i],
                            mode,
                            flags: 0,
                            present_id,
                            guest_submit_ns: now_ns,
                            readback_buffer_handle: HeliosHandle::NULL,
                            wait_semaphores: sems,
                        };
                        let mut w = BinWriter::with_capacity(128);
                        if req.encode(&mut w).is_err() {
                            vk::Result::ERROR_INITIALIZATION_FAILED
                        } else {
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
                        }
                    } else if use_async_readback {
                        sc.submit_and_present_async_readback_shm(
                            &dev,
                            q,
                            qf,
                            qi,
                            image_indices[i],
                            present_id,
                            now_ns,
                            demote_flag,
                            sems,
                            t_pres,
                        )
                    } else {
                        // Class C Explicit Sync (Frame 1 / demotion / UC BAR2 / 1-slot SHM / ReadbackStream).
                        sc.drain_pending_readback(&dev, false, Duration::from_secs(2));
                        let sync_slot_idx = 0usize;
                        let readback_buf =
                            if let Some(rb) = sc.readback_shm_slots.get(sync_slot_idx) {
                                crate::vk13::ensure_deps_on_queue(
                                    &dev,
                                    q,
                                    &[sc.swapchain_handle, rb.buffer_handle, rb.memory_handle],
                                );
                                rb.buffer_handle
                            } else {
                                crate::vk13::ensure_deps_on_queue(&dev, q, &[sc.swapchain_handle]);
                                HeliosHandle::NULL
                            };
                        // On Write-Back SHM (`helios_shm.sys` WB / Linux WB), NEVER enable RLE4 or
                        // host-side dirty-diff (`#119`: RLE4 is +9.81 ms slower than 0.9 ms raw WB copy!).
                        // Keep dirty-row + RLE4 + adaptive bypass for legacy uncached BAR2 & stream mode.
                        let req_flags = match mode {
                            PresentMode::ReadbackShm if cached_wb => {
                                (if needs_full {
                                    WSI_PRESENT_FLAG_FULL_FRAME
                                } else {
                                    0
                                }) | demote_flag
                            }
                            PresentMode::ReadbackShm => {
                                WSI_PRESENT_FLAG_ALLOW_SHM_DELTA
                                    | WSI_PRESENT_FLAG_ALLOW_RLE4
                                    | if needs_full {
                                        WSI_PRESENT_FLAG_FULL_FRAME
                                    } else {
                                        0
                                    }
                                    | demote_flag
                            }
                            PresentMode::ReadbackStream => {
                                WSI_PRESENT_FLAG_ALLOW_RLE4 | demote_flag
                            }
                            PresentMode::DirectZeroCopy => 0,
                        };
                        let req = WsiPresentReq {
                            swapchain_handle: sc.swapchain_handle,
                            queue_family_index: qf,
                            queue_index: qi,
                            image_index: image_indices[i],
                            mode,
                            flags: req_flags,
                            present_id,
                            guest_submit_ns: now_ns,
                            readback_buffer_handle: readback_buf,
                            wait_semaphores: sems,
                        };
                        let mut w = BinWriter::with_capacity(128);
                        if req.encode(&mut w).is_err() {
                            vk::Result::ERROR_INITIALIZATION_FAILED
                        } else {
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
                                    match WsiPresentResp::decode_borrowed(&mut r) {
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
                                                    sc.width.saturating_mul(format_bytes_per_pixel(
                                                        sc.vk_format,
                                                    )
                                                        as u32)
                                                };
                                                let y0 = resp.dirty_y_start.min(sc.height);
                                                let y1 = resp.dirty_y_end.min(sc.height);
                                                let (local_res, timing, wire_bytes) = match mode {
                                                    PresentMode::DirectZeroCopy => (
                                                        vk::Result::SUCCESS,
                                                        PresentTiming::default(),
                                                        0usize,
                                                    ),
                                                    PresentMode::ReadbackShm => sc
                                                        .present_readback_shm(
                                                            &dev,
                                                            sync_slot_idx,
                                                            &resp,
                                                            stride,
                                                            needs_full,
                                                            t_local.is_some(),
                                                        ),
                                                    PresentMode::ReadbackStream => sc
                                                        .present_readback_stream(
                                                            resp.width,
                                                            resp.height,
                                                            stride,
                                                            resp.pixel_encoding,
                                                            resp.stream_pixels,
                                                        ),
                                                };
                                                if let (Some(rm), Some(tl)) = (rpc_ms, t_local) {
                                                    crate::helios_profile_log(format_args!(
                                                        "[HELIOS_PROFILE] present_split mode={:?} enc={} dirty={}..{}/{} wire={} KiB thr={} fmt={} rgba={} rpc={:.1}ms copy={:.1}ms blt={:.1}ms local={:.1}ms",
                                                        mode,
                                                        resp.pixel_encoding,
                                                        y0,
                                                        y1,
                                                        sc.height,
                                                        wire_bytes / 1024,
                                                        timing.threads,
                                                        sc.vk_format,
                                                        is_rgba_format(sc.vk_format),
                                                        rm,
                                                        timing.copy_ms,
                                                        timing.blt_ms,
                                                        tl.elapsed().as_secs_f64() * 1000.0
                                                    ));
                                                }
                                                local_res
                                            }
                                        }
                                        Err(_) => vk::Result::ERROR_DEVICE_LOST,
                                    }
                                }
                                Err(_) => vk::Result::ERROR_DEVICE_LOST,
                            }
                        }
                    };
                    if let Some(start) = t_pres {
                        crate::helios_profile_log(format_args!(
                            "[HELIOS_PROFILE] present mode={:?} {}x{} res={:?} dt={:.1}ms",
                            mode,
                            sc.width,
                            sc.height,
                            present_res,
                            start.elapsed().as_secs_f64() * 1000.0
                        ));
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
            let start = Instant::now();
            let spin_deadline = start.checked_add(Duration::from_micros(250));
            let deadline = if timeout == u64::MAX {
                None
            } else {
                start.checked_add(Duration::from_nanos(timeout))
            };
            let _wp_fg = crate::transport::flight_recorder::InFlightGuard::enter(
                crate::transport::flight_recorder::KIND_WAIT_PRESENT,
                crate::transport::flight_recorder::STAGE_WAIT_PRESENT_SPIN,
                0,
                helios_proto::opcodes::OP_WSI_WAIT_FOR_PRESENT,
                present_id,
                ((sc.present_id_sync_slot as u64) << 48) | (present_id & 0x0000_FFFF_FFFF_FFFF),
            );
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
                let now = Instant::now();
                if let Some(dl) = deadline {
                    if now >= dl {
                        return vk::Result::TIMEOUT;
                    }
                }
                if spin_deadline.is_some_and(|sd| now < sd) {
                    std::hint::spin_loop();
                } else {
                    crate::vk13::sleep_high_res(Duration::from_micros(250));
                }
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

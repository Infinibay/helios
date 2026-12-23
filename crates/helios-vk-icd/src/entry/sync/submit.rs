//! Queue submission (`submit_batch`, `vkQueueSubmit`, `vkQueueSubmit2`) and idle waits.

use crate::*;

#[inline]
#[allow(clippy::too_many_arguments)]
fn encode_queue_submit2_header(
    w: &mut BinWriter,
    qf: u32,
    qi: u32,
    fence_h: HeliosHandle,
    fence_signal_epoch: u64,
    wait_sems: &[SemaphoreSubmitDesc],
    signal_sems: &[SemaphoreSubmitDesc],
    cmd_stream_count: u32,
) -> Result<(), helios_proto::codec::ProtoError> {
    w.write_u32(qf);
    w.write_u32(qi);
    w.write_handle(fence_h);
    w.write_u64(fence_signal_epoch);
    w.write_slice_with(wait_sems, |w, s| {
        w.write_handle(s.semaphore_handle);
        w.write_u64(s.value);
        w.write_u64(s.stage_mask);
        Ok(())
    })?;
    w.write_slice_with(signal_sems, |w, s| {
        w.write_handle(s.semaphore_handle);
        w.write_u64(s.value);
        w.write_u64(s.stage_mask);
        Ok(())
    })?;
    w.write_u32(cmd_stream_count);
    Ok(())
}

/// Submits `cbs` directly from borrowed `CmdRecorder::finalized_bytes` slices (zero intermediate
/// `Vec<u8>` clones) while preserving `HostShadow` flush/readback ordering and >8 MiB chunk splitting.
fn submit_cb_batch(
    dev: &Arc<IcdDeviceInner>,
    qf: u32,
    qi: u32,
    mut wait_sems: Vec<SemaphoreSubmitDesc>,
    mut signal_sems: Vec<SemaphoreSubmitDesc>,
    cbs: &[*const IcdCommandBuffer],
    fence: vk::Fence,
) -> vk::Result {
    if dev.transport.is_device_lost() {
        return vk::Result::ERROR_DEVICE_LOST;
    }
    if !wait_sems.is_empty() || !signal_sems.is_empty() {
        let h = dev.handles.lock();
        for s in &mut wait_sems {
            s.semaphore_handle = h.resolve_semaphore_host_handle(s.semaphore_handle);
        }
        for s in &mut signal_sems {
            s.semaphore_handle = h.resolve_semaphore_host_handle(s.semaphore_handle);
        }
    }
    let q = dev.transport.select_thread_queue();
    let track_shadows = crate::memory::GuestMemoryManager::any_host_shadow_active();
    // H8 fix: flush any persistently mapped `HostShadow` fallback allocations before submitting
    // so `HOST_COHERENT` writes are visible to the host GPU even when `vkUnmapMemory` /
    // `vkFlushMappedMemoryRanges` was not called. (`COHERENT_SHM` bypasses lock-free in ~1 ns!)
    // Hold `shadow_readback_lock` across BOTH dirty-block extraction AND `OP_VK_WRITE_MEMORY_RANGE`
    // enqueueing so no sibling thread can call `barrier_all_queues_on` or read back stale pre-flush
    // bytes before every dirty block is already in the SHM ring!
    let t_prof = if helios_profile_enabled() {
        Some(Instant::now())
    } else {
        None
    };
    let (shadow_bytes, shadow_wire_bytes, shadow_ranges, shadow_stats, scan_ms, send_ms, lock_ms) =
        if track_shadows && dev.memory.lock().has_mapped_shadows() {
            let _sync_guard = dev.shadow_readback_lock.lock();
            let merge_gap = if dev.transport.is_shm() { 0 } else { 4096 };
            let (shadow_flushes, stats) = {
                let mut mem = dev.memory.lock();
                let st = if t_prof.is_some() {
                    mem.mapped_shadow_stats()
                } else {
                    (0, 0)
                };
                (mem.flush_all_mapped_shadows_coalesced(merge_gap), st)
            };
            let scan_dt = t_prof.map_or(0.0, |s| s.elapsed().as_secs_f64() * 1000.0);
            let t_send = t_prof.map(|_| Instant::now());
            let ranges = shadow_flushes.len();
            let bytes: usize = shadow_flushes.iter().map(|(_, _, d)| d.len()).sum();
            let (wire_bytes, slock_ms) = write_memory_ranges_batched(dev, q, &shadow_flushes);
            let send_dt = t_send.map_or(0.0, |s| s.elapsed().as_secs_f64() * 1000.0);
            (bytes, wire_bytes, ranges, stats, scan_dt, send_dt, slock_ms)
        } else {
            (0, 0, 0, (0, 0), 0.0, 0.0, 0.0)
        };
    if t_prof.is_some() && (shadow_bytes > 0 || scan_ms >= 2.0) {
        helios_profile_log(format_args!(
            "[HELIOS_PROFILE] shadow_flush allocs={} ww={}/{} ranges={} bytes={} KiB wire={} KiB scan={:.1}ms slock={:.1}ms send={:.1}ms",
            shadow_stats.0,
            shadow_stats.1,
            shadow_stats.0,
            shadow_ranges,
            shadow_bytes / 1024,
            shadow_wire_bytes / 1024,
            scan_ms,
            lock_ms,
            send_ms
        ));
    }

    let fence_h = HeliosHandle(fence.as_raw());
    // Enforce cross-queue causal ordering (`OP_CTRL_WAIT_QUEUE_SEQ`) across ALL sibling queues
    // before submitting GPU work so pipelines, buffers, images, descriptors, fences, and semaphores
    // created on worker threads are guaranteed visible (`last_sent_seq` >= every handle's `origin_seq`).
    dev.transport.barrier_all_queues_on(q, dev.context_id);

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
    let mut final_origin: Option<(u16, u64)> = None;
    let mut gpu_write_ranges: Vec<(HeliosHandle, u64, u64)> = Vec::new();
    let mut has_compute_dispatch = false;

    if cbs.is_empty() {
        let est_cap = 64 + (wait_sems.len() + signal_sems.len()) * 24;
        let mut w = BinWriter::with_capacity(est_cap);
        if let Err(e) = encode_queue_submit2_header(
            &mut w,
            qf,
            qi,
            fence_h,
            fence_signal_epoch,
            &wait_sems,
            &signal_sems,
            0,
        ) {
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
            Ok((q_used, seq)) => final_origin = Some((q_used, seq)),
            Err(e) => {
                log::error!("helios-vk-icd: OP_VK_QUEUE_SUBMIT2 send failed: {e:?}");
                return vk::Result::ERROR_DEVICE_LOST;
            }
        }
    } else if cbs.len() == 1 {
        let w = {
            // SAFETY: Caller verified every pointer in `cbs` is a non-null `IcdCommandBuffer`.
            let rec = unsafe { &*cbs[0] }.recorder.lock();
            let est_cap =
                64 + rec.finalized_bytes.len() + 8 + (wait_sems.len() + signal_sems.len()) * 24;
            let mut w = BinWriter::with_capacity(est_cap);
            if let Err(e) = encode_queue_submit2_header(
                &mut w,
                qf,
                qi,
                fence_h,
                fence_signal_epoch,
                &wait_sems,
                &signal_sems,
                1,
            )
            .and_then(|()| w.write_bytes(&rec.finalized_bytes))
            {
                log::error!("helios-vk-icd: QueueSubmit2Req encode failed: {e:?}");
                return vk::Result::ERROR_INITIALIZATION_FAILED;
            }
            if track_shadows {
                gpu_write_ranges.extend_from_slice(&rec.gpu_write_ranges);
                has_compute_dispatch |= rec.has_compute_dispatch;
            }
            w
        };
        match dev.transport.send_async_on_queue(
            q,
            OP_VK_QUEUE_SUBMIT2,
            0,
            dev.context_id,
            w.as_slice(),
        ) {
            Ok((q_used, seq)) => final_origin = Some((q_used, seq)),
            Err(e) => {
                log::error!("helios-vk-icd: OP_VK_QUEUE_SUBMIT2 send failed: {e:?}");
                return vk::Result::ERROR_DEVICE_LOST;
            }
        }
    } else {
        // Compute chunk boundaries `(start, end, byte_len)` locking one CB at a time.
        let mut chunks: Vec<(usize, usize, usize)> = Vec::new();
        let mut chunk_start = 0usize;
        let mut chunk_bytes = 0usize;
        for (i, &raw_cb) in cbs.iter().enumerate() {
            // SAFETY: Caller verified every pointer in `cbs` is a non-null `IcdCommandBuffer`.
            let len = unsafe { &*raw_cb }.recorder.lock().finalized_bytes.len();
            if i > chunk_start && chunk_bytes.saturating_add(len) > MAX_SUBMIT_CMD_BYTES {
                chunks.push((chunk_start, i, chunk_bytes));
                chunk_start = i;
                chunk_bytes = 0;
            }
            chunk_bytes = chunk_bytes.saturating_add(len);
        }
        chunks.push((chunk_start, cbs.len(), chunk_bytes));

        let chunk_count = chunks.len();
        for (ci, (start, end, est_bytes)) in chunks.into_iter().enumerate() {
            let is_first = ci == 0;
            let is_last = ci + 1 == chunk_count;
            let wait_slice = if is_first { wait_sems.as_slice() } else { &[] };
            let sig_slice = if is_last { signal_sems.as_slice() } else { &[] };
            let chunk_cb_count = (end - start) as u32;
            let est_cap =
                64 + est_bytes + (end - start) * 8 + (wait_slice.len() + sig_slice.len()) * 24;
            let mut w = BinWriter::with_capacity(est_cap);
            if let Err(e) = encode_queue_submit2_header(
                &mut w,
                qf,
                qi,
                if is_last { fence_h } else { HeliosHandle::NULL },
                if is_last { fence_signal_epoch } else { 0 },
                wait_slice,
                sig_slice,
                chunk_cb_count,
            ) {
                log::error!("helios-vk-icd: QueueSubmit2Req encode failed: {e:?}");
                return vk::Result::ERROR_INITIALIZATION_FAILED;
            }
            for &raw_cb in &cbs[start..end] {
                // SAFETY: Caller verified every pointer in `cbs` is a non-null `IcdCommandBuffer`.
                let rec = unsafe { &*raw_cb }.recorder.lock();
                if let Err(e) = w.write_bytes(&rec.finalized_bytes) {
                    log::error!("helios-vk-icd: QueueSubmit2Req encode failed: {e:?}");
                    return vk::Result::ERROR_INITIALIZATION_FAILED;
                }
                if track_shadows {
                    gpu_write_ranges.extend_from_slice(&rec.gpu_write_ranges);
                    has_compute_dispatch |= rec.has_compute_dispatch;
                }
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
    }
    if let Some((q_used, seq)) = final_origin {
        if !fence_h.is_null() || !signal_sems.is_empty() {
            let mut h = dev.handles.lock();
            if !fence_h.is_null() {
                h.stamp_origin(fence_h, q_used, seq);
            }
            for s in &signal_sems {
                h.stamp_origin(s.semaphore_handle, q_used, seq);
            }
        }
    }
    // Mark GPU-written ranges ONLY after `OP_VK_QUEUE_SUBMIT2` has been enqueued and CPU shadow
    // writes flushed, preventing a concurrent `vkWaitForFences` on an earlier fence from pulling
    // stale pre-flush host bytes over fresh CPU writes!
    if track_shadows && (!gpu_write_ranges.is_empty() || has_compute_dispatch) {
        mark_submitted_gpu_writes(dev, &gpu_write_ranges, has_compute_dispatch);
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
                return submit_cb_batch(&dev, qf, qi, Vec::new(), Vec::new(), &[], fence);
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
            const STACK_CBS: usize = 16;
            let mut cb_stack = [core::ptr::null::<IcdCommandBuffer>(); STACK_CBS];
            let mut cb_heap: Vec<*const IcdCommandBuffer> = Vec::new();
            let mut cb_stack_len = 0usize;
            if si.command_buffer_count > 0 && !si.p_command_buffers.is_null() {
                // SAFETY: Caller supplies `command_buffer_count` valid `IcdCommandBuffer` handles.
                let cbs = unsafe {
                    slice::from_raw_parts(si.p_command_buffers, si.command_buffer_count as usize)
                };
                if cbs.len() <= STACK_CBS {
                    for &cb in cbs {
                        let raw_cb = cb.as_raw() as usize as *const IcdCommandBuffer;
                        if !raw_cb.is_null() {
                            cb_stack[cb_stack_len] = raw_cb;
                            cb_stack_len += 1;
                        }
                    }
                } else {
                    cb_heap.reserve(cbs.len());
                    for &cb in cbs {
                        let raw_cb = cb.as_raw() as usize as *const IcdCommandBuffer;
                        if !raw_cb.is_null() {
                            cb_heap.push(raw_cb);
                        }
                    }
                }
            }
            let cb_ptrs = if cb_heap.is_empty() {
                &cb_stack[..cb_stack_len]
            } else {
                cb_heap.as_slice()
            };
            let batch_fence = if idx + 1 == submits.len() {
                fence
            } else {
                vk::Fence::null()
            };
            let res = submit_cb_batch(&dev, qf, qi, wait_sems, signal_sems, cb_ptrs, batch_fence);
            if res != vk::Result::SUCCESS {
                return res;
            }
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
                return submit_cb_batch(&dev, qf, qi, Vec::new(), Vec::new(), &[], fence);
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
            const STACK_CBS: usize = 16;
            let mut cb_stack = [core::ptr::null::<IcdCommandBuffer>(); STACK_CBS];
            let mut cb_heap: Vec<*const IcdCommandBuffer> = Vec::new();
            let mut cb_stack_len = 0usize;
            if si.command_buffer_info_count > 0 && !si.p_command_buffer_infos.is_null() {
                // SAFETY: Caller supplies `command_buffer_info_count` entries.
                let infos = unsafe {
                    slice::from_raw_parts(
                        si.p_command_buffer_infos,
                        si.command_buffer_info_count as usize,
                    )
                };
                if infos.len() <= STACK_CBS {
                    for cbi in infos {
                        let raw_cb =
                            cbi.command_buffer.as_raw() as usize as *const IcdCommandBuffer;
                        if !raw_cb.is_null() {
                            cb_stack[cb_stack_len] = raw_cb;
                            cb_stack_len += 1;
                        }
                    }
                } else {
                    cb_heap.reserve(infos.len());
                    for cbi in infos {
                        let raw_cb =
                            cbi.command_buffer.as_raw() as usize as *const IcdCommandBuffer;
                        if !raw_cb.is_null() {
                            cb_heap.push(raw_cb);
                        }
                    }
                }
            }
            let cb_ptrs = if cb_heap.is_empty() {
                &cb_stack[..cb_stack_len]
            } else {
                cb_heap.as_slice()
            };
            let batch_fence = if idx + 1 == submits.len() {
                fence
            } else {
                vk::Fence::null()
            };
            let res = submit_cb_batch(&dev, qf, qi, wait_sems, signal_sems, cb_ptrs, batch_fence);
            if res != vk::Result::SUCCESS {
                return res;
            }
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
                if vr == vk::Result::SUCCESS
                    && crate::memory::GuestMemoryManager::any_host_shadow_active()
                    && dev.memory.lock().has_pending_gpu_readbacks()
                {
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
                if vr == vk::Result::SUCCESS
                    && crate::memory::GuestMemoryManager::any_host_shadow_active()
                    && dev.memory.lock().has_pending_gpu_readbacks()
                {
                    sync_mapped_shadows_from_host(&dev, 0);
                }
                vr
            }
            Err(_) => vk::Result::ERROR_DEVICE_LOST,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use helios_proto::handle::HandleType;
    use helios_proto::vulkan::QueueSubmit2Req;

    #[test]
    fn zero_clone_submit_encoding_matches_queue_submit2_req_wire_format() {
        let fence_h = HeliosHandle::pack(HandleType::Fence, 0, 1, 7);
        let wait_sems = vec![SemaphoreSubmitDesc {
            semaphore_handle: HeliosHandle::pack(HandleType::Semaphore, 0, 1, 1),
            value: 11,
            stage_mask: 0x0000_0400,
        }];
        let signal_sems = vec![
            SemaphoreSubmitDesc {
                semaphore_handle: HeliosHandle::pack(HandleType::Semaphore, 0, 1, 2),
                value: 12,
                stage_mask: 0x0001_0000,
            },
            SemaphoreSubmitDesc {
                semaphore_handle: HeliosHandle::pack(HandleType::Semaphore, 0, 1, 3),
                value: 0,
                stage_mask: 0x0000_FFFF,
            },
        ];
        let streams: Vec<Vec<u8>> = vec![
            vec![0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88],
            vec![0xAA; 16],
        ];

        let expected_req = QueueSubmit2Req {
            queue_family_index: 2,
            queue_index: 1,
            fence_handle: fence_h,
            fence_signal_epoch: 55,
            wait_semaphores: wait_sems.clone(),
            signal_semaphores: signal_sems.clone(),
            cmd_streams: streams.clone(),
        };
        let mut expected_w = BinWriter::new();
        expected_req.encode(&mut expected_w).unwrap();

        let mut borrowed_w = BinWriter::new();
        encode_queue_submit2_header(
            &mut borrowed_w,
            2,
            1,
            fence_h,
            55,
            &wait_sems,
            &signal_sems,
            streams.len() as u32,
        )
        .unwrap();
        for s in &streams {
            borrowed_w.write_bytes(s).unwrap();
        }

        assert_eq!(borrowed_w.as_slice(), expected_w.as_slice());
        let mut reader = BinReader::new(borrowed_w.as_slice());
        let decoded = QueueSubmit2Req::decode(&mut reader).unwrap();
        assert_eq!(decoded, expected_req);
    }
}

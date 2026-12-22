//! Queue submission (`submit_batch`, `vkQueueSubmit`, `vkQueueSubmit2`) and idle waits.

use crate::*;

pub(crate) fn submit_batch(
    dev: &Arc<IcdDeviceInner>,
    qf: u32,
    qi: u32,
    mut wait_sems: Vec<SemaphoreSubmitDesc>,
    mut signal_sems: Vec<SemaphoreSubmitDesc>,
    cmd_streams: Vec<Vec<u8>>,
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
    let (shadow_bytes, shadow_wire_bytes, shadow_ranges, shadow_stats, scan_ms, send_ms, lock_ms) =
        if dev.memory.lock().has_mapped_shadows() {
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
    let total_cmd_bytes: usize = cmd_streams.iter().map(Vec::len).sum();
    let mut final_origin: Option<(u16, u64)> = None;
    let signal_sem_handles: Vec<HeliosHandle> = if signal_sems.is_empty() {
        Vec::new()
    } else {
        signal_sems.iter().map(|s| s.semaphore_handle).collect()
    };

    if cmd_streams.len() <= 1 || total_cmd_bytes <= MAX_SUBMIT_CMD_BYTES {
        let est_cap = 64
            + total_cmd_bytes
            + cmd_streams.len() * 8
            + (wait_sems.len() + signal_sems.len()) * 24;
        let req = QueueSubmit2Req {
            queue_family_index: qf,
            queue_index: qi,
            fence_handle: fence_h,
            fence_signal_epoch,
            wait_semaphores: wait_sems,
            signal_semaphores: signal_sems,
            cmd_streams,
        };
        let mut w = BinWriter::with_capacity(est_cap);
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
            Ok((q_used, seq)) => final_origin = Some((q_used, seq)),
            Err(e) => {
                log::error!("helios-vk-icd: OP_VK_QUEUE_SUBMIT2 send failed: {e:?}");
                return vk::Result::ERROR_DEVICE_LOST;
            }
        }
    } else {
        let mut chunks: Vec<Vec<Vec<u8>>> = Vec::new();
        let mut cur: Vec<Vec<u8>> = Vec::new();
        let mut cur_bytes = 0usize;
        for s in cmd_streams {
            if !cur.is_empty() && cur_bytes.saturating_add(s.len()) > MAX_SUBMIT_CMD_BYTES {
                chunks.push(std::mem::take(&mut cur));
                cur_bytes = 0;
            }
            cur_bytes = cur_bytes.saturating_add(s.len());
            cur.push(s);
        }
        if !cur.is_empty() {
            chunks.push(cur);
        }

        let chunk_count = chunks.len();
        let mut wait_opt = Some(wait_sems);
        let mut sig_opt = Some(signal_sems);
        for (ci, chunk_streams) in chunks.into_iter().enumerate() {
            let is_last = ci + 1 == chunk_count;
            let chunk_bytes: usize = chunk_streams.iter().map(Vec::len).sum();
            let req = QueueSubmit2Req {
                queue_family_index: qf,
                queue_index: qi,
                fence_handle: if is_last { fence_h } else { HeliosHandle::NULL },
                fence_signal_epoch: if is_last { fence_signal_epoch } else { 0 },
                wait_semaphores: wait_opt.take().unwrap_or_default(),
                signal_semaphores: if is_last {
                    sig_opt.take().unwrap_or_default()
                } else {
                    Vec::new()
                },
                cmd_streams: chunk_streams,
            };
            let mut w = BinWriter::with_capacity(64 + chunk_bytes + req.cmd_streams.len() * 8);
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
    }
    if let Some((q_used, seq)) = final_origin {
        if !fence_h.is_null() || !signal_sem_handles.is_empty() {
            let mut h = dev.handles.lock();
            if !fence_h.is_null() {
                h.stamp_origin(fence_h, q_used, seq);
            }
            for sh in signal_sem_handles {
                h.stamp_origin(sh, q_used, seq);
            }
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
            let mut cmd_streams = Vec::with_capacity(si.command_buffer_count as usize);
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
            let mut cmd_streams = Vec::with_capacity(si.command_buffer_info_count as usize);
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

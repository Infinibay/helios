//! Device memory allocation, mapping, `COHERENT_SHM` fast path, and `HostShadow` flush/readback.

use crate::*;

// ---------------------------------------------------------------------------
// Memory Management (`COHERENT_SHM` zero-copy + shadow fallback)
// ---------------------------------------------------------------------------

/// Returns `true` when `memory_type_index` is eligible for `COHERENT_SHM` sub-allocation.
///
/// Strictly requires an exact match against `coherent_memory_type_index` and excludes any
/// `DEVICE_LOCAL` memory type so unified-heap iGPUs/APUs (Intel ANV, AMD APU) never hijack
/// `DEVICE_LOCAL` allocations into `COHERENT_SHM`.
#[inline]
pub(crate) fn is_memory_type_eligible_for_shm(
    memory_type_index: u32,
    coherent_memory_type_index: u32,
    req_flags: vk::MemoryPropertyFlags,
) -> bool {
    !req_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        && memory_type_index == coherent_memory_type_index
}

pub(crate) unsafe extern "system" fn vk_allocate_memory(
    device: vk::Device,
    p_allocate_info: *const vk::MemoryAllocateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_memory: *mut vk::DeviceMemory,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_allocate_info.is_null() || p_memory.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_allocate_info` checked non-null above.
        let ai = unsafe { &*p_allocate_info };
        let mem_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::DeviceMemory, |q| {
                dev.transport.consumed_cmd_seq(q)
            }) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };

        // Parse `pNext` flags & dedicated allocation info BEFORE `COHERENT_SHM` routing so
        // dedicated allocations or unsupported BDA requests never get silently sub-allocated
        // into a `COHERENT_SHM` super-slab.
        let mut allocate_flags = 0u32;
        let mut dedicated_image = HeliosHandle::NULL;
        let mut dedicated_buffer = HeliosHandle::NULL;
        // SAFETY: Valid Vulkan `pNext` chain.
        unsafe {
            if let Some(fi) = find_pnext_const::<vk::MemoryAllocateFlagsInfo<'_>>(
                ai.p_next,
                vk::StructureType::MEMORY_ALLOCATE_FLAGS_INFO,
            ) {
                allocate_flags = fi.flags.as_raw();
            }
            if let Some(di) = find_pnext_const::<vk::MemoryDedicatedAllocateInfo<'_>>(
                ai.p_next,
                vk::StructureType::MEMORY_DEDICATED_ALLOCATE_INFO,
            ) {
                dedicated_image = HeliosHandle(di.image.as_raw());
                dedicated_buffer = HeliosHandle(di.buffer.as_raw());
            }
        }
        let is_dedicated = !dedicated_image.is_null() || !dedicated_buffer.is_null();
        let wants_bda = (allocate_flags & vk::MemoryAllocateFlags::DEVICE_ADDRESS.as_raw()) != 0;
        let shm_supports_bda = dev.bda_active && {
            let coh_bit = 1u32
                .checked_shl(dev.snapshot.coherent_shm_memory_type_index)
                .unwrap_or(0);
            dev.buffer_req_table
                .lookup_local(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw(), 256)
                .map(|(_, _, bits)| (bits & coh_bit) != 0)
                .unwrap_or(false)
        };
        let allow_shm_fastpath = !is_dedicated && (!wants_bda || shm_supports_bda);

        let req_flags = dev
            .snapshot
            .memory_types
            .get(ai.memory_type_index as usize)
            .map(|m| vk::MemoryPropertyFlags::from_raw(m.property_flags))
            .unwrap_or_else(vk::MemoryPropertyFlags::empty);
        let host_visible = req_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE);

        // Fast path: `COHERENT_SHM` sub-allocation inside pre-imported super-slabs (0 host allocs!).
        // Restrict strictly to `coherent_memory_type_index()` (never `DEVICE_LOCAL`) so Intel ANV
        // unified-heap / AMD APU `DEVICE_LOCAL` allocations are never hijacked into `COHERENT_SHM`.
        let shm_suballoc = if allow_shm_fastpath {
            let mut mem = dev.memory.lock();
            let eligible_for_shm = is_memory_type_eligible_for_shm(
                ai.memory_type_index,
                mem.coherent_memory_type_index(),
                req_flags,
            );
            if mem.is_coherent_shm_active() && eligible_for_shm {
                let res = mem.try_alloc_shm(mem_h, ai.allocation_size, |q| {
                    dev.transport.consumed_cmd_seq(q)
                });
                if res.is_none() && helios_profile_enabled() && host_visible {
                    helios_profile_log(format_args!(
                        "[HELIOS_PROFILE] alloc SHM MISS size={} MiB type={} dedicated={} wants_bda={} shm_bda={}",
                        ai.allocation_size / (1024 * 1024),
                        ai.memory_type_index,
                        is_dedicated,
                        wants_bda,
                        shm_supports_bda
                    ));
                }
                res
            } else {
                if helios_profile_enabled() && host_visible {
                    helios_profile_log(format_args!(
                        "[HELIOS_PROFILE] alloc SHM INELIGIBLE size={} KiB type={} coh_type={} shm_active={} dedicated={} wants_bda={} shm_bda={}",
                        ai.allocation_size / 1024,
                        ai.memory_type_index,
                        mem.coherent_memory_type_index(),
                        mem.is_coherent_shm_active(),
                        is_dedicated,
                        wants_bda,
                        shm_supports_bda
                    ));
                }
                None
            }
        } else {
            if helios_profile_enabled() && host_visible {
                helios_profile_log(format_args!(
                    "[HELIOS_PROFILE] alloc SHM BLOCKED size={} KiB type={} dedicated={} wants_bda={} shm_bda={} bda_active={}",
                    ai.allocation_size / 1024,
                    ai.memory_type_index,
                    is_dedicated,
                    wants_bda,
                    shm_supports_bda,
                    dev.bda_active
                ));
            }
            None
        };

        if let Some((super_slab_id, slab_offset)) = shm_suballoc {
            let mut w = BinWriter::with_capacity(48);
            RegisterShmMemoryReq {
                memory_handle: mem_h,
                super_slab_id,
                slab_offset,
                size: ai.allocation_size,
            }
            .encode(&mut w);
            match dev.transport.send_async(
                OP_VK_REGISTER_SHM_MEMORY,
                0,
                dev.context_id,
                w.as_slice(),
            ) {
                Ok((q, seq)) => {
                    dev.handles.lock().stamp_origin(mem_h, q, seq);
                    // SAFETY: `p_memory` checked non-null above.
                    unsafe {
                        *p_memory = vk::DeviceMemory::from_raw(mem_h.raw());
                    }
                    return vk::Result::SUCCESS;
                }
                Err(_) => {
                    dev.memory.lock().free_memory(mem_h, 0, 0);
                    dev.handles
                        .lock()
                        .free_quarantined(HandleType::DeviceMemory, mem_h, 0, 0);
                    return vk::Result::ERROR_DEVICE_LOST;
                }
            }
        }

        // Host VRAM / shadow-buffered allocation: ensure causal order for any dedicated resource.
        let q = dev.transport.select_thread_queue();
        if is_dedicated {
            vk13::ensure_deps_on_queue(&dev, q, &[dedicated_image, dedicated_buffer]);
        }

        let mut w = BinWriter::with_capacity(64);
        AllocateMemoryReq {
            memory_handle: mem_h,
            allocation_size: ai.allocation_size,
            memory_type_index: ai.memory_type_index,
            allocate_flags,
            dedicated_image,
            dedicated_buffer,
        }
        .encode(&mut w);

        let needs_sync = ai.allocation_size > 64 * 1024 * 1024
            || dev
                .transport
                .live_vram_budget()
                .map(|b| b.pressure_level != 0)
                .unwrap_or(false);

        if needs_sync {
            let Ok((_, resp_bytes)) = dev.transport.call_sync_on_queue(
                q,
                OP_VK_ALLOCATE_MEMORY,
                0,
                dev.context_id,
                w.as_slice(),
            ) else {
                dev.handles
                    .lock()
                    .free_quarantined(HandleType::DeviceMemory, mem_h, 0, 0);
                return vk::Result::ERROR_DEVICE_LOST;
            };
            let mut r = BinReader::new(&resp_bytes);
            if let Ok(vr) = VkResultResp::decode(&mut r) {
                let res = vk::Result::from_raw(vr.vk_result);
                if res != vk::Result::SUCCESS {
                    dev.handles
                        .lock()
                        .free_quarantined(HandleType::DeviceMemory, mem_h, 0, 0);
                    return res;
                }
            }
            dev.memory.lock().register_host_alloc(
                mem_h,
                ai.allocation_size,
                ai.memory_type_index,
                host_visible,
            );
        } else {
            let Ok((q_used, seq)) = dev.transport.send_async_on_queue(
                q,
                OP_VK_ALLOCATE_MEMORY,
                0,
                dev.context_id,
                w.as_slice(),
            ) else {
                dev.handles
                    .lock()
                    .free_quarantined(HandleType::DeviceMemory, mem_h, 0, 0);
                return vk::Result::ERROR_DEVICE_LOST;
            };
            dev.handles.lock().stamp_origin(mem_h, q_used, seq);
            dev.memory.lock().register_host_alloc(
                mem_h,
                ai.allocation_size,
                ai.memory_type_index,
                host_visible,
            );
        }

        // SAFETY: `p_memory` checked non-null above.
        unsafe {
            *p_memory = vk::DeviceMemory::from_raw(mem_h.raw());
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_free_memory(
    device: vk::Device,
    memory: vk::DeviceMemory,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        if memory == vk::DeviceMemory::null() {
            return;
        }
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        let mem_h = HeliosHandle(memory.as_raw());
        let _rb_guard = dev.shadow_readback_lock.lock();
        let q = dev.transport.select_thread_queue();
        dev.transport.barrier_all_queues_on(q, dev.context_id);
        let mut w = BinWriter::with_capacity(16);
        DestroyHandleReq { handle: mem_h }.encode(&mut w);
        let (q_used, seq) = dev
            .transport
            .send_async_on_queue(q, OP_VK_FREE_MEMORY, 0, dev.context_id, w.as_slice())
            .unwrap_or((q, 0));
        dev.memory.lock().free_memory(mem_h, q_used, seq);
        dev.handles
            .lock()
            .free_quarantined(HandleType::DeviceMemory, mem_h, q_used, seq);
    });
}

pub(crate) fn helios_profile_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("HELIOS_PROFILE").ok().as_deref() == Some("1")
            || std::env::var("HELIOS_PROFILE_FILE")
                .ok()
                .is_some_and(|s| !s.trim().is_empty())
    })
}

/// Emits a `[HELIOS_PROFILE]` diagnostic line to `HELIOS_PROFILE_FILE` (when set — works even
/// inside Windows GUI / CEF sandboxed child processes without an inherited stderr handle) or
/// falls back to `eprintln!`. Zero cost when profiling is disabled.
pub(crate) fn helios_profile_log(args: std::fmt::Arguments<'_>) {
    static LOG_FILE: std::sync::OnceLock<Option<Mutex<std::fs::File>>> = std::sync::OnceLock::new();
    let file_opt = LOG_FILE.get_or_init(|| {
        let path = std::env::var("HELIOS_PROFILE_FILE").ok()?;
        let trimmed = path.trim();
        if trimmed.is_empty() {
            return None;
        }
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(trimmed)
            .ok()
            .map(Mutex::new)
    });
    if let Some(m) = file_opt {
        use std::io::Write;
        let mut f = m.lock();
        let _ = writeln!(f, "[pid={}] {args}", std::process::id());
    } else {
        eprintln!("{args}");
    }
}

/// Uploads a batch of `(memory_handle, offset, data)` shadow ranges cleanly, collapsing
/// `st.stream.lock()` acquisitions, dependency checks, and handle origin stamps across the batch.
/// Returns `(total_wire_bytes, stream_lock_wait_ms)` for profiling diagnostics.
pub(crate) fn write_memory_ranges_batched(
    dev: &Arc<IcdDeviceInner>,
    q: u16,
    ranges: &[(HeliosHandle, u64, Vec<u8>)],
) -> (usize, f64) {
    if ranges.is_empty() {
        return (0, 0.0);
    }
    if dev.transport.is_shm() {
        let mut raw_bytes = 0usize;
        for (mem_h, offset, data) in ranges {
            raw_bytes += data.len();
            write_memory_range_chunked(dev, q, *mem_h, *offset, data);
        }
        return (raw_bytes, 0.0);
    }
    let max_chunk = dev.transport.max_transfer_chunk_bytes();
    let mut encoded_packets: Vec<Vec<u8>> = Vec::with_capacity(ranges.len());
    let mut unique_handles: Vec<HeliosHandle> = Vec::with_capacity(ranges.len().min(8));
    for (mem_h, offset, data) in ranges {
        if data.is_empty() {
            continue;
        }
        if !unique_handles.contains(mem_h) {
            unique_handles.push(*mem_h);
        }
        let mut pos = 0usize;
        while pos < data.len() {
            let end = (pos + max_chunk).min(data.len());
            let chunk = &data[pos..end];
            let mut w = BinWriter::with_capacity(20 + chunk.len());
            w.write_handle(*mem_h);
            w.write_u64(offset + pos as u64);
            if w.write_bytes(chunk).is_ok() {
                encoded_packets.push(w.into_vec());
            }
            pos = end;
        }
    }
    if encoded_packets.is_empty() {
        return (0, 0.0);
    }
    let batch: Vec<(u16, u16, u64, &[u8])> = encoded_packets
        .iter()
        .map(|p| (OP_VK_WRITE_MEMORY_RANGE, 0u16, dev.context_id, p.as_slice()))
        .collect();
    match dev.transport.send_async_batch_on_queue(q, &batch) {
        Ok((q_used, last_seq, wire_bytes, lock_wait_ns)) => {
            if last_seq != 0 {
                let mut h = dev.handles.lock();
                for mem_h in unique_handles {
                    h.stamp_origin(mem_h, q_used, last_seq);
                }
            }
            (wire_bytes, lock_wait_ns as f64 / 1_000_000.0)
        }
        Err(_) => (0, 0.0),
    }
}

pub(crate) fn write_memory_range_chunked(
    dev: &Arc<IcdDeviceInner>,
    q: u16,
    mem_h: HeliosHandle,
    offset: u64,
    data: &[u8],
) {
    if data.is_empty() {
        return;
    }
    vk13::ensure_deps_on_queue(dev, q, &[mem_h]);
    let max_chunk = dev.transport.max_transfer_chunk_bytes();
    let mut pos = 0usize;
    let mut last_seq = None;
    let mut w = BinWriter::with_capacity(32 + data.len().min(max_chunk));
    while pos < data.len() {
        let end = (pos + max_chunk).min(data.len());
        let chunk = &data[pos..end];
        w.clear();
        w.write_handle(mem_h);
        w.write_u64(offset + pos as u64);
        if w.write_bytes(chunk).is_ok() {
            if let Ok((q_used, seq)) = dev.transport.send_async_on_queue(
                q,
                OP_VK_WRITE_MEMORY_RANGE,
                0,
                dev.context_id,
                w.as_slice(),
            ) {
                last_seq = Some((q_used, seq));
            }
        }
        pos = end;
    }
    if let Some((q_used, seq)) = last_seq {
        dev.handles.lock().stamp_origin(mem_h, q_used, seq);
    }
}

pub(crate) fn read_memory_range_chunked(
    dev: &Arc<IcdDeviceInner>,
    q: u16,
    mem_h: HeliosHandle,
    offset: u64,
    size: u64,
    preserve_cpu_dirty: bool,
) {
    if size == 0 {
        return;
    }
    vk13::ensure_deps_on_queue(dev, q, &[mem_h]);
    let max_chunk: u64 = dev.transport.max_transfer_chunk_bytes() as u64;
    let mut done = 0u64;
    while done < size {
        let cur_sz = (size - done).min(max_chunk);
        let cur_off = offset + done;
        let mut w = BinWriter::with_capacity(32);
        ReadMemoryRangeReq {
            memory_handle: mem_h,
            offset: cur_off,
            size: cur_sz,
        }
        .encode(&mut w);
        match dev.transport.call_sync_on_queue(
            q,
            OP_VK_READ_MEMORY_RANGE,
            0,
            dev.context_id,
            w.as_slice(),
        ) {
            Ok((_, resp_bytes)) => {
                let mut br = BinReader::new(&resp_bytes);
                match ReadMemoryRangeResp::decode(&mut br) {
                    Ok(resp) if vk::Result::from_raw(resp.vk_result) == vk::Result::SUCCESS => {
                        let mut mem = dev.memory.lock();
                        if preserve_cpu_dirty {
                            mem.write_shadow_range_preserving_cpu_dirty(mem_h, cur_off, &resp.data);
                        } else {
                            mem.write_shadow_range(mem_h, cur_off, &resp.data);
                        }
                    }
                    _ => break,
                }
            }
            Err(_) => break,
        }
        done += cur_sz;
    }
}

/// Pulls fresh host GPU-written bytes into any persistently mapped `HostShadow` buffers that were
/// explicitly targeted by a submitted GPU transfer or compute dispatch.
/// Zero-cost no-op for `COHERENT_SHM` and CPU-only uniform/vertex upload buffers.
pub(crate) fn sync_mapped_shadows_from_host(dev: &Arc<IcdDeviceInner>, q: u16) {
    let t0 = if helios_profile_enabled() {
        Some(Instant::now())
    } else {
        None
    };
    let _rb_guard = dev.shadow_readback_lock.lock();
    let rb_lock_ms = t0.map_or(0.0, |s| s.elapsed().as_secs_f64() * 1000.0);
    let ranges = dev.memory.lock().take_pending_gpu_readback_shadows();
    if ranges.is_empty() {
        return;
    }
    let range_count = ranges.len();
    let total_bytes: u64 = ranges.iter().map(|(_, _, sz)| *sz).sum();
    let mut stream_lock_ms = 0.0;
    let t_rpc = t0.map(|_| Instant::now());

    if !dev.transport.is_shm() {
        // Pipeline ALL pending `OP_VK_READ_MEMORY_RANGE` chunks in a single atomic stream RTT!
        let max_chunk: u64 = dev.transport.max_transfer_chunk_bytes() as u64;
        let mut req_meta: Vec<(HeliosHandle, u64)> = Vec::with_capacity(ranges.len());
        let mut req_payloads: Vec<Vec<u8>> = Vec::with_capacity(ranges.len());
        for (mem_h, off, sz) in ranges {
            if sz == 0 {
                continue;
            }
            let mut done = 0u64;
            while done < sz {
                let cur_sz = (sz - done).min(max_chunk);
                let cur_off = off + done;
                let mut w = BinWriter::with_capacity(24);
                ReadMemoryRangeReq {
                    memory_handle: mem_h,
                    offset: cur_off,
                    size: cur_sz,
                }
                .encode(&mut w);
                req_meta.push((mem_h, cur_off));
                req_payloads.push(w.into_vec());
                done += cur_sz;
            }
        }
        if !req_payloads.is_empty() {
            let batch: Vec<(u16, u16, u64, &[u8])> = req_payloads
                .iter()
                .map(|p| (OP_VK_READ_MEMORY_RANGE, 0u16, dev.context_id, p.as_slice()))
                .collect();
            if let Ok(batch_res) = dev.transport.call_sync_batch_on_queue(q, &batch) {
                stream_lock_ms = batch_res.lock_wait_ns as f64 / 1_000_000.0;
                let mut mem = dev.memory.lock();
                for ((mem_h, cur_off), (_, resp_bytes)) in
                    req_meta.into_iter().zip(batch_res.replies)
                {
                    let mut br = BinReader::new(&resp_bytes);
                    if let Ok(resp) = ReadMemoryRangeResp::decode(&mut br) {
                        if vk::Result::from_raw(resp.vk_result) == vk::Result::SUCCESS {
                            mem.write_shadow_range_preserving_cpu_dirty(mem_h, cur_off, &resp.data);
                        }
                    }
                }
            }
        }
    } else {
        for (mem_h, off, sz) in ranges {
            read_memory_range_chunked(dev, q, mem_h, off, sz, true);
        }
    }

    if let Some(start) = t0 {
        if total_bytes > 0 {
            let rpc_ms = t_rpc.map_or(0.0, |s| s.elapsed().as_secs_f64() * 1000.0);
            helios_profile_log(format_args!(
                "[HELIOS_PROFILE] shadow_readback ranges={} bytes={} KiB dt={:.1}ms rblock={:.1}ms slock={:.1}ms rpc={:.1}ms",
                range_count,
                total_bytes / 1024,
                start.elapsed().as_secs_f64() * 1000.0,
                rb_lock_ms,
                stream_lock_ms,
                rpc_ms
            ));
        }
    }
}

pub(crate) fn mark_submitted_gpu_writes(
    dev: &Arc<IcdDeviceInner>,
    gpu_write_ranges: &[(HeliosHandle, u64, u64)],
    has_compute_dispatch: bool,
) {
    if gpu_write_ranges.is_empty() && !has_compute_dispatch {
        return;
    }
    let mem_ranges: Vec<(HeliosHandle, u64, u64)> = if gpu_write_ranges.is_empty() {
        Vec::new()
    } else {
        let h = dev.handles.lock();
        gpu_write_ranges
            .iter()
            .filter_map(|&(bh, rel_off, rel_sz)| {
                let m = h.buffers.get(&bh.raw())?;
                if m.bound_memory.is_null() || m.size == 0 || rel_off >= m.size {
                    return None;
                }
                let avail = m.size.saturating_sub(rel_off);
                let eff_sz = if rel_sz == u64::MAX {
                    avail
                } else {
                    rel_sz.min(avail)
                };
                if eff_sz == 0 {
                    return None;
                }
                Some((
                    m.bound_memory,
                    m.bound_offset.saturating_add(rel_off),
                    eff_sz,
                ))
            })
            .collect()
    };
    let mut mem = dev.memory.lock();
    for (mh, off, sz) in mem_ranges {
        mem.mark_pending_gpu_readback_range(mh, off, sz);
    }
    if has_compute_dispatch {
        mem.mark_storage_shadows_pending_readback();
    }
}

pub(crate) unsafe extern "system" fn vk_map_memory(
    device: vk::Device,
    memory: vk::DeviceMemory,
    offset: vk::DeviceSize,
    size: vk::DeviceSize,
    _flags: vk::MemoryMapFlags,
    pp_data: *mut *mut c_void,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_MEMORY_MAP_FAILED, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if pp_data.is_null() {
            return vk::Result::ERROR_MEMORY_MAP_FAILED;
        }
        let mem_h = HeliosHandle(memory.as_raw());
        let _rb_guard = dev.shadow_readback_lock.lock();
        let res = {
            let mut mem = dev.memory.lock();
            let had_shadow = mem.is_shadow_write_watch_active(mem_h).is_some();
            let mapped = mem.map_memory(mem_h, offset, size);
            let pull_ranges = if let Ok((_, false)) = mapped {
                if !had_shadow && helios_profile_enabled() {
                    if let Some((alloc_sz, ww)) = mem.is_shadow_write_watch_active(mem_h) {
                        helios_profile_log(format_args!(
                            "[HELIOS_PROFILE] write_watch_init size={} KiB ww_active={}",
                            alloc_sz / 1024,
                            ww
                        ));
                    }
                }
                mem.take_shadow_readback_on_map(mem_h)
            } else {
                Vec::new()
            };
            (mapped, pull_ranges)
        };
        match res.0 {
            Ok((ptr, _is_shm)) => {
                if !res.1.is_empty() {
                    let q = dev.transport.select_thread_queue();
                    for (off, sz) in res.1 {
                        read_memory_range_chunked(&dev, q, mem_h, off, sz, true);
                    }
                }
                // SAFETY: `pp_data` checked non-null above.
                unsafe {
                    *pp_data = ptr.cast::<c_void>();
                }
                vk::Result::SUCCESS
            }
            Err(code) => vk::Result::from_raw(code),
        }
    })
}

pub(crate) unsafe extern "system" fn vk_map_memory2(
    device: vk::Device,
    p_memory_map_info: *const vk::MemoryMapInfoKHR<'_>,
    pp_data: *mut *mut c_void,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_MEMORY_MAP_FAILED, || {
        if p_memory_map_info.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_memory_map_info` checked non-null above.
        let info = unsafe { &*p_memory_map_info };
        // SAFETY: Delegates to `vk_map_memory`.
        unsafe {
            vk_map_memory(
                device,
                info.memory,
                info.offset,
                info.size,
                info.flags,
                pp_data,
            )
        }
    })
}

pub(crate) unsafe extern "system" fn vk_unmap_memory2(
    device: vk::Device,
    p_memory_unmap_info: *const vk::MemoryUnmapInfoKHR<'_>,
) -> vk::Result {
    ffi_guard(vk::Result::SUCCESS, || {
        if p_memory_unmap_info.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_memory_unmap_info` checked non-null above.
        let info = unsafe { &*p_memory_unmap_info };
        // SAFETY: Delegates to `vk_unmap_memory`.
        unsafe {
            vk_unmap_memory(device, info.memory);
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_unmap_memory(device: vk::Device, memory: vk::DeviceMemory) {
    ffi_guard((), || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        let mem_h = HeliosHandle(memory.as_raw());
        let _rb_guard = dev.shadow_readback_lock.lock();
        let flushes = dev.memory.lock().unmap_memory(mem_h);
        if !flushes.is_empty() {
            let q = dev.transport.select_thread_queue();
            for (offset, data) in flushes {
                write_memory_range_chunked(&dev, q, mem_h, offset, &data);
            }
        }
    });
}

pub(crate) unsafe extern "system" fn vk_flush_mapped_memory_ranges(
    device: vk::Device,
    range_count: u32,
    p_ranges: *const vk::MappedMemoryRange<'_>,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if range_count == 0 {
            return vk::Result::SUCCESS;
        }
        if p_ranges.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: Caller supplies `range_count` ranges.
        let ranges = unsafe { slice::from_raw_parts(p_ranges, range_count as usize) };
        let _rb_guard = dev.shadow_readback_lock.lock();
        let q = dev.transport.select_thread_queue();
        let merge_gap = if dev.transport.is_shm() { 0 } else { 4096 };
        let mut batch_ranges: Vec<(HeliosHandle, u64, Vec<u8>)> = Vec::new();
        {
            let mut mem = dev.memory.lock();
            for r in ranges {
                let mem_h = HeliosHandle(r.memory.as_raw());
                // Returns empty for `COHERENT_SHM` (0 wire traffic!) and flushes only modified blocks.
                for (off, data) in
                    mem.flush_shadow_range_coalesced(mem_h, r.offset, r.size, merge_gap)
                {
                    batch_ranges.push((mem_h, off, data));
                }
            }
        }
        let _ = write_memory_ranges_batched(&dev, q, &batch_ranges);
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_invalidate_mapped_memory_ranges(
    device: vk::Device,
    range_count: u32,
    p_ranges: *const vk::MappedMemoryRange<'_>,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if range_count == 0 {
            return vk::Result::SUCCESS;
        }
        if p_ranges.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: Caller supplies `range_count` ranges.
        let ranges = unsafe { slice::from_raw_parts(p_ranges, range_count as usize) };
        let _rb_guard = dev.shadow_readback_lock.lock();
        let q = dev.transport.select_thread_queue();
        for r in ranges {
            let mem_h = HeliosHandle(r.memory.as_raw());
            // Skip wire readback for `COHERENT_SHM` (already hardware-coherent!), O(1) bounds check.
            if let Some((off, sz)) = dev
                .memory
                .lock()
                .shadow_range_bounds(mem_h, r.offset, r.size)
            {
                read_memory_range_chunked(&dev, q, mem_h, off, sz, false);
            }
        }
        vk::Result::SUCCESS
    })
}

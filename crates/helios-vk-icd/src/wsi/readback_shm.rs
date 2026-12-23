//! `ReadbackShm` `COHERENT_SHM` buffer lifecycle, 2-slot pipelined async presentation, and
//! local pixel presentation helpers for `IcdSwapchain`.

use super::pixels::*;
use super::swapchain::IcdSwapchain;
use super::*;

pub(super) struct ReadbackShmBuffer {
    pub(super) buffer_handle: HeliosHandle,
    pub(super) memory_handle: HeliosHandle,
    pub(super) byte_len: usize,
}

/// In-flight async `ReadbackShm` slot awaiting host GPU copy completion via `timeline_sync_slot`.
#[derive(Clone, Copy, Debug)]
pub(super) struct PendingReadbackSlot {
    pub(super) slot_idx: usize,
    pub(super) encode_done_val: u64,
    pub(super) stride: u32,
}

/// Double-buffered `ReadbackShm` pipeline state allowing Frame N GPU render + DMA copy to overlap
/// with Frame N-1 WB AVX2 copy + Win32 `BitBlt`.
#[derive(Default)]
pub(super) struct ReadbackPipelineState {
    pub(super) next_slot: usize,
    pub(super) pending: Option<PendingReadbackSlot>,
}

/// Allocates a single guest `COHERENT_SHM` `VkBuffer` for `ReadbackShm` (0 host `memcpy`).
pub(super) fn try_alloc_readback_shm_buffer(
    dev: &Arc<IcdDeviceInner>,
    width: u32,
    height: u32,
    vk_format: i32,
) -> Option<ReadbackShmBuffer> {
    let bpp = super::pixels::format_bytes_per_pixel(vk_format);
    let byte_len = (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(bpp)?;
    if byte_len == 0 {
        return None;
    }
    let (buf_h, mem_h, slab_id, slab_off) = {
        let mut mem = dev.memory.lock();
        if !mem.is_coherent_shm_active() {
            return None;
        }
        let mut handles = dev.handles.lock();
        let mem_h = handles.alloc(HandleType::DeviceMemory, |q| {
            dev.transport.consumed_cmd_seq(q)
        })?;
        let Some((slab_id, slab_off)) = mem.try_alloc_shm(mem_h, byte_len as u64, |q| {
            dev.transport.consumed_cmd_seq(q)
        }) else {
            handles.free_quarantined(HandleType::DeviceMemory, mem_h, 0, 0);
            return None;
        };
        let Some(buf_h) = handles.alloc(HandleType::Buffer, |q| dev.transport.consumed_cmd_seq(q))
        else {
            mem.free_memory(mem_h, 0, 0);
            handles.free_quarantined(HandleType::DeviceMemory, mem_h, 0, 0);
            return None;
        };
        (buf_h, mem_h, slab_id, slab_off)
    };

    let mut w1 = BinWriter::with_capacity(64);
    RegisterShmMemoryReq {
        memory_handle: mem_h,
        super_slab_id: slab_id,
        slab_offset: slab_off,
        size: byte_len as u64,
    }
    .encode(&mut w1);
    let Ok((q_mem, seq_mem)) = dev.transport.send_async_on_queue(
        0,
        OP_VK_REGISTER_SHM_MEMORY,
        0,
        dev.context_id,
        w1.as_slice(),
    ) else {
        dev.memory.lock().free_memory(mem_h, 0, 0);
        let mut h = dev.handles.lock();
        h.free_quarantined(HandleType::Buffer, buf_h, 0, 0);
        h.free_quarantined(HandleType::DeviceMemory, mem_h, 0, 0);
        return None;
    };

    let mut w2 = BinWriter::with_capacity(64);
    CreateBufferReq {
        buffer_handle: buf_h,
        flags: 0,
        size: byte_len as u64,
        usage: vk::BufferUsageFlags::TRANSFER_DST.as_raw(),
        usage2: 0,
        sharing_mode: vk::SharingMode::EXCLUSIVE.as_raw() as u32,
        queue_family_indices: Vec::new(),
    }
    .encode(&mut w2);
    let Ok(_) =
        dev.transport
            .send_async_on_queue(0, OP_VK_CREATE_BUFFER, 0, dev.context_id, w2.as_slice())
    else {
        let mut wm = BinWriter::with_capacity(16);
        DestroyHandleReq { handle: mem_h }.encode(&mut wm);
        let (fq, fseq) = dev
            .transport
            .send_async_on_queue(0, OP_VK_FREE_MEMORY, 0, dev.context_id, wm.as_slice())
            .unwrap_or((q_mem, seq_mem));
        dev.memory.lock().free_memory(mem_h, fq, fseq);
        let mut h = dev.handles.lock();
        h.free_quarantined(HandleType::Buffer, buf_h, fq, fseq);
        h.free_quarantined(HandleType::DeviceMemory, mem_h, fq, fseq);
        return None;
    };

    let mut w3 = BinWriter::with_capacity(64);
    let bind_req = BindMemoryBatchReq {
        binds: vec![BindMemoryEntry {
            resource_handle: buf_h,
            memory_handle: mem_h,
            memory_offset: 0,
        }],
    };
    let bind_res = bind_req.encode(&mut w3).ok().and_then(|()| {
        dev.transport
            .send_async_on_queue(
                0,
                OP_VK_BIND_BUFFER_MEMORY2,
                0,
                dev.context_id,
                w3.as_slice(),
            )
            .ok()
    });
    let Some((q_bind, seq_bind)) = bind_res else {
        let mut wb = BinWriter::with_capacity(16);
        DestroyHandleReq { handle: buf_h }.encode(&mut wb);
        let _ = dev.transport.send_async_on_queue(
            0,
            OP_VK_DESTROY_BUFFER,
            0,
            dev.context_id,
            wb.as_slice(),
        );
        let mut wm = BinWriter::with_capacity(16);
        DestroyHandleReq { handle: mem_h }.encode(&mut wm);
        let (fq, fseq) = dev
            .transport
            .send_async_on_queue(0, OP_VK_FREE_MEMORY, 0, dev.context_id, wm.as_slice())
            .unwrap_or((q_mem, seq_mem));
        dev.memory.lock().free_memory(mem_h, fq, fseq);
        let mut h = dev.handles.lock();
        h.free_quarantined(HandleType::Buffer, buf_h, fq, fseq);
        h.free_quarantined(HandleType::DeviceMemory, mem_h, fq, fseq);
        return None;
    };

    {
        let mut h = dev.handles.lock();
        h.stamp_origin(mem_h, q_mem, seq_mem);
        h.stamp_origin(buf_h, q_bind, seq_bind);
    }

    Some(ReadbackShmBuffer {
        buffer_handle: buf_h,
        memory_handle: mem_h,
        byte_len,
    })
}

/// Allocates up to `desired_slots` (typically 2 for double-buffered async pipelining) SHM
/// readback buffers, degrading gracefully to 1 slot if SHM heap is tight.
pub(super) fn try_alloc_readback_shm_slots(
    dev: &Arc<IcdDeviceInner>,
    width: u32,
    height: u32,
    vk_format: i32,
    desired_slots: usize,
) -> Vec<ReadbackShmBuffer> {
    let mut slots = Vec::with_capacity(desired_slots);
    for _ in 0..desired_slots {
        match try_alloc_readback_shm_buffer(dev, width, height, vk_format) {
            Some(buf) => slots.push(buf),
            None => break,
        }
    }
    slots
}

pub(super) fn destroy_readback_shm_slots(
    dev: &Arc<IcdDeviceInner>,
    queue: u16,
    fallback_seq: u64,
    slots: &[ReadbackShmBuffer],
) {
    for rb in slots {
        let mut wb = BinWriter::with_capacity(16);
        DestroyHandleReq {
            handle: rb.buffer_handle,
        }
        .encode(&mut wb);
        let _ = dev.transport.send_async_on_queue(
            queue,
            OP_VK_DESTROY_BUFFER,
            0,
            dev.context_id,
            wb.as_slice(),
        );
        let mut wm = BinWriter::with_capacity(16);
        DestroyHandleReq {
            handle: rb.memory_handle,
        }
        .encode(&mut wm);
        let (mq, mseq) = dev
            .transport
            .send_async_on_queue(queue, OP_VK_FREE_MEMORY, 0, dev.context_id, wm.as_slice())
            .unwrap_or((queue, fallback_seq));
        dev.memory.lock().free_memory(rb.memory_handle, mq, mseq);
        let mut h = dev.handles.lock();
        h.free_quarantined(HandleType::Buffer, rb.buffer_handle, mq, mseq);
        h.free_quarantined(HandleType::DeviceMemory, rb.memory_handle, mq, mseq);
    }
}

/// Waits locally (~15 ns `StatusBlockRef` atomic reads, zero RPCs) until `timeline_sync_slot`
/// reaches `target_val`, aborting cleanly on device lost or bounded timeout.
pub(super) fn wait_readback_timeline_slot(
    dev: &Arc<IcdDeviceInner>,
    timeline_sync_slot: u16,
    target_val: u64,
    max_wait: Duration,
) -> bool {
    if timeline_sync_slot == u16::MAX || target_val == 0 {
        return true;
    }
    if dev
        .transport
        .read_sync_slot(timeline_sync_slot)
        .is_some_and(|v| v >= target_val)
    {
        return true;
    }
    let start = Instant::now();
    let spin_us = if cfg!(target_os = "windows") {
        500
    } else {
        100
    };
    let spin_deadline = start.checked_add(Duration::from_micros(spin_us));
    let total_deadline = start.checked_add(max_wait);
    let mut in_spin = spin_deadline.is_some();
    let mut spin_iters = 0u32;
    let mut yields = 0u32;
    let mut sleep_us = 100u64;
    loop {
        if dev.transport.is_device_lost() {
            return false;
        }
        if dev
            .transport
            .read_sync_slot(timeline_sync_slot)
            .is_some_and(|v| v >= target_val)
        {
            return true;
        }
        if in_spin {
            spin_iters = spin_iters.wrapping_add(1);
            if (spin_iters & 15) != 0 {
                std::hint::spin_loop();
                continue;
            }
            let now = Instant::now();
            if total_deadline.is_some_and(|dl| now >= dl) {
                return false;
            }
            if spin_deadline.is_some_and(|sd| now < sd) {
                std::hint::spin_loop();
                continue;
            }
            in_spin = false;
        }
        let now = Instant::now();
        if total_deadline.is_some_and(|dl| now >= dl) {
            return false;
        }
        if yields < 16 {
            yields += 1;
            std::thread::yield_now();
        } else {
            let nap = Duration::from_micros(sleep_us);
            let capped =
                total_deadline.map_or(nap, |dl| nap.min(dl.saturating_duration_since(now)));
            if !capped.is_zero() {
                crate::vk13::sleep_high_res(capped);
            }
            sleep_us = (sleep_us * 2).min(500);
        }
    }
}

impl IcdSwapchain {
    /// Submits Frame N async `ReadbackShm` into the next double-buffered SHM slot and overlaps
    /// its GPU render/DMA copy with waiting for & presenting Frame N-1 from the alternate slot.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn submit_and_present_async_readback_shm(
        &self,
        dev: &Arc<IcdDeviceInner>,
        q: u16,
        qf: u32,
        qi: u32,
        image_index: u32,
        present_id: u64,
        now_ns: u64,
        demote_flag: u16,
        sems: Vec<HeliosHandle>,
        t_pres: Option<Instant>,
    ) -> vk::Result {
        let slot_idx = {
            let mut pipe = self.readback_pipeline.lock();
            let s = pipe.next_slot % self.readback_shm_slots.len();
            pipe.next_slot = (s + 1) % self.readback_shm_slots.len();
            s
        };
        let rb = &self.readback_shm_slots[slot_idx];
        crate::vk13::ensure_deps_on_queue(
            dev,
            q,
            &[self.swapchain_handle, rb.buffer_handle, rb.memory_handle],
        );
        let req = WsiPresentReq {
            swapchain_handle: self.swapchain_handle,
            queue_family_index: qf,
            queue_index: qi,
            image_index,
            mode: PresentMode::ReadbackShm,
            flags: WSI_PRESENT_FLAG_ASYNC_READBACK | demote_flag,
            present_id,
            guest_submit_ns: now_ns,
            readback_buffer_handle: rb.buffer_handle,
            wait_semaphores: sems,
        };
        let mut w = BinWriter::with_capacity(128);
        if req.encode(&mut w).is_err() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let Ok((q_used, seq_used)) = dev.transport.send_async_on_queue(
            q,
            OP_WSI_PRESENT,
            FLAG_END_OF_FRAME,
            dev.context_id,
            w.as_slice(),
        ) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        {
            let mut h = dev.handles.lock();
            h.stamp_origin(self.swapchain_handle, q_used, seq_used);
            h.stamp_origin(rb.buffer_handle, q_used, seq_used);
        }
        let frame_seq = self
            .pacer
            .lock()
            .record_present(image_index, present_id as u32, now_ns);
        let encode_done_val = frame_seq.saturating_mul(2);
        let stride = self
            .width
            .saturating_mul(format_bytes_per_pixel(self.vk_format) as u32);
        let prev = self
            .readback_pipeline
            .lock()
            .pending
            .replace(PendingReadbackSlot {
                slot_idx,
                encode_done_val,
                stride,
            });
        let Some(prev_slot) = prev else {
            return vk::Result::SUCCESS;
        };
        let t_wait = t_pres.map(|_| Instant::now());
        if !wait_readback_timeline_slot(
            dev,
            self.timeline_sync_slot,
            prev_slot.encode_done_val,
            Duration::from_secs(5),
        ) {
            return if dev.transport.is_device_lost() {
                vk::Result::ERROR_DEVICE_LOST
            } else {
                vk::Result::SUCCESS
            };
        }
        let wait_ms = t_wait.map(|t| t.elapsed().as_secs_f64() * 1000.0);
        let t_local = t_pres.map(|_| Instant::now());
        let (local_res, timing, wire_bytes) =
            self.present_readback_shm_slot_raw(dev, prev_slot.slot_idx, prev_slot.stride);
        if let (Some(wm), Some(tl)) = (wait_ms, t_local) {
            crate::helios_profile_log(format_args!(
                "[HELIOS_PROFILE] present_split mode=ReadbackShmAsync enc=0 dirty=0..{}/{} wire={} KiB thr={} fmt={} rgba={} rpc={:.1}ms copy={:.1}ms blt={:.1}ms local={:.1}ms",
                self.height,
                self.height,
                wire_bytes / 1024,
                timing.threads,
                self.vk_format,
                is_rgba_format(self.vk_format),
                wm,
                timing.copy_ms,
                timing.blt_ms,
                tl.elapsed().as_secs_f64() * 1000.0
            ));
        }
        local_res
    }

    /// Waits for any in-flight pipelined async `ReadbackShm` slot to finish copying on the host
    /// GPU, optionally presenting it to the OS window before switching modes or destroying buffers.
    pub(super) fn drain_pending_readback(
        &self,
        dev: &Arc<IcdDeviceInner>,
        present_to_screen: bool,
        max_wait: Duration,
    ) {
        let Some(prev) = self.readback_pipeline.lock().pending.take() else {
            return;
        };
        if wait_readback_timeline_slot(dev, self.timeline_sync_slot, prev.encode_done_val, max_wait)
            && present_to_screen
        {
            let _ = self.present_readback_shm_slot_raw(dev, prev.slot_idx, prev.stride);
        }
    }

    /// Presents a raw full-frame `ReadbackShm` slot directly from WB `COHERENT_SHM` memory into
    /// the native window presenter (`Win32Presenter` / `WaylandPresenter` / staging fallback).
    pub(super) fn present_readback_shm_slot_raw(
        &self,
        dev: &Arc<IcdDeviceInner>,
        slot_idx: usize,
        stride: u32,
    ) -> (vk::Result, PresentTiming, usize) {
        let Some(rb) = self.readback_shm_slots.get(slot_idx) else {
            return (vk::Result::SUCCESS, PresentTiming::default(), 0);
        };
        let cached_wb = dev.transport.is_shm_cached_wb();
        let raw_ptr_opt = {
            let mem = dev.memory.lock();
            // SAFETY: Caller waited for `encode_done_val` in `timeline_sync_slot`.
            unsafe { mem.coherent_shm_read_ptr(rb.memory_handle, 0, rb.byte_len) }
        };
        if let Some((res, tm)) = raw_ptr_opt.and_then(|src_ptr| {
            // SAFETY: `self` owns `rb.memory_handle` for this call and SHM BAR2 stays mapped.
            unsafe {
                self.presenter.lock().present_from_raw_ptr_rect(
                    self.width,
                    self.height,
                    0,
                    self.height,
                    stride,
                    self.vk_format,
                    src_ptr,
                    rb.byte_len,
                    cached_wb,
                )
            }
        }) {
            return (res, tm, rb.byte_len);
        }
        let mut staging = self.readback_staging.lock();
        if staging.len() != rb.byte_len {
            staging.resize(rb.byte_len, 0);
        }
        let copied = {
            let mem = dev.memory.lock();
            // SAFETY: Caller waited for `encode_done_val` in `timeline_sync_slot`.
            unsafe { mem.copy_from_coherent_shm(rb.memory_handle, 0, &mut staging) }
        };
        if copied {
            let (res, tm) = self.presenter.lock().present(
                self.width,
                self.height,
                stride,
                self.vk_format,
                &staging,
            );
            (res, tm, rb.byte_len)
        } else {
            (
                vk::Result::ERROR_SURFACE_LOST_KHR,
                PresentTiming::default(),
                rb.byte_len,
            )
        }
    }

    /// Executes synchronous local `ReadbackShm` presentation (identical-frame skip, RLE4-compacted
    /// SHM readback, or parallel striped BAR2 read + partial-rect `BitBlt`).
    pub(super) fn present_readback_shm(
        &self,
        dev: &Arc<IcdDeviceInner>,
        slot_idx: usize,
        resp: &helios_proto::present::WsiPresentRespBorrowed<'_>,
        stride: u32,
        needs_full: bool,
        profile_local: bool,
    ) -> (vk::Result, PresentTiming, usize) {
        let y0 = resp.dirty_y_start.min(self.height);
        let y1 = resp.dirty_y_end.min(self.height);
        let pixel_encoding = resp.pixel_encoding;
        let shm_payload_len = resp.shm_payload_len;
        let Some(rb) = self.readback_shm_slots.get(slot_idx) else {
            return (vk::Result::SUCCESS, PresentTiming::default(), 0);
        };
        if y0 >= y1 && !needs_full {
            return (vk::Result::SUCCESS, PresentTiming::default(), 0);
        }
        let cached_wb = dev.transport.is_shm_cached_wb();
        let raw_ptr_opt = {
            let mem = dev.memory.lock();
            // SAFETY: Sync `OP_WSI_PRESENT` reply guarantees host finished writing `rb`.
            unsafe { mem.coherent_shm_read_ptr(rb.memory_handle, 0, rb.byte_len) }
        };
        if pixel_encoding == PIXEL_ENCODING_RLE4
            && shm_payload_len > 0
            && (shm_payload_len as usize) <= rb.byte_len
        {
            let shm_len = shm_payload_len as usize;
            let mut staging = self.readback_staging.lock();
            if staging.len() < shm_len {
                staging.resize(shm_len, 0);
            }
            let t_bar = profile_local.then(Instant::now);
            let (copied_ok, bar_thr) = if let Some(src_ptr) = raw_ptr_opt {
                // SAFETY: `shm_len <= rb.byte_len` verified above.
                let thr = unsafe {
                    parallel_copy_bytes_from_shm(src_ptr, &mut staging[..shm_len], cached_wb)
                };
                (true, thr)
            } else {
                let mem = dev.memory.lock();
                let ok = unsafe {
                    mem.copy_from_coherent_shm(rb.memory_handle, 0, &mut staging[..shm_len])
                };
                (ok, 1)
            };
            let bar_ms = t_bar.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
            if !copied_ok {
                return (
                    vk::Result::ERROR_SURFACE_LOST_KHR,
                    PresentTiming::default(),
                    shm_len,
                );
            }
            if let Some((res, mut tm)) = self.presenter.lock().present_rle4_rect(
                self.width,
                self.height,
                y0,
                y1,
                self.vk_format,
                &staging[..shm_len],
            ) {
                tm.copy_ms += bar_ms;
                tm.threads = bar_thr;
                return (res, tm, shm_len);
            }
            let expected = (self.width as usize)
                .saturating_mul(self.height as usize)
                .saturating_mul(4);
            let mut raw_full = vec![0u8; expected];
            if decompress_pixels_rle4(&staging[..shm_len], &mut raw_full, false) {
                let (res, mut tm) = self.presenter.lock().present(
                    self.width,
                    self.height,
                    stride,
                    self.vk_format,
                    &raw_full,
                );
                tm.copy_ms += bar_ms;
                tm.threads = bar_thr;
                return (res, tm, shm_len);
            }
            return (
                vk::Result::ERROR_SURFACE_LOST_KHR,
                PresentTiming::default(),
                shm_len,
            );
        }

        let band_bytes = (y1.saturating_sub(y0) as usize).saturating_mul(stride as usize);
        if let Some((res, tm)) = raw_ptr_opt.and_then(|src_ptr| {
            // SAFETY: `self` owns `rb.memory_handle` for this call and SHM BAR2 stays mapped.
            unsafe {
                self.presenter.lock().present_from_raw_ptr_rect(
                    self.width,
                    self.height,
                    y0,
                    y1,
                    stride,
                    self.vk_format,
                    src_ptr,
                    rb.byte_len,
                    cached_wb,
                )
            }
        }) {
            return (res, tm, band_bytes);
        }

        let mut staging = self.readback_staging.lock();
        if staging.len() != rb.byte_len {
            staging.resize(rb.byte_len, 0);
        }
        let copied = {
            let mem = dev.memory.lock();
            // SAFETY: Sync `OP_WSI_PRESENT` reply guarantees host finished writing `rb`.
            unsafe { mem.copy_from_coherent_shm(rb.memory_handle, 0, &mut staging) }
        };
        if copied {
            let (res, tm) = self.presenter.lock().present(
                self.width,
                self.height,
                stride,
                self.vk_format,
                &staging,
            );
            (res, tm, rb.byte_len)
        } else {
            (
                vk::Result::ERROR_SURFACE_LOST_KHR,
                PresentTiming::default(),
                rb.byte_len,
            )
        }
    }

    /// Executes local `ReadbackStream` presentation (`PIXEL_ENCODING_RLE4` direct into DIB or raw).
    pub(super) fn present_readback_stream(
        &self,
        width: u32,
        height: u32,
        stride: u32,
        pixel_encoding: u8,
        stream_pixels: &[u8],
    ) -> (vk::Result, PresentTiming, usize) {
        let wbytes = stream_pixels.len();
        if pixel_encoding == PIXEL_ENCODING_RLE4 {
            if let Some((res, tm)) =
                self.presenter
                    .lock()
                    .present_rle4(width, height, self.vk_format, stream_pixels)
            {
                return (res, tm, wbytes);
            }
            let expected = (width as usize)
                .saturating_mul(height as usize)
                .saturating_mul(4);
            let mut staging = self.readback_staging.lock();
            if staging.len() != expected {
                staging.resize(expected, 0);
            }
            if decompress_pixels_rle4(stream_pixels, &mut staging, false) {
                let (res, tm) =
                    self.presenter
                        .lock()
                        .present(width, height, stride, self.vk_format, &staging);
                return (res, tm, wbytes);
            }
            return (
                vk::Result::ERROR_SURFACE_LOST_KHR,
                PresentTiming::default(),
                wbytes,
            );
        }
        let (res, tm) =
            self.presenter
                .lock()
                .present(width, height, stride, self.vk_format, stream_pixels);
        (res, tm, wbytes)
    }
}

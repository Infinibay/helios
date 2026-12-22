//! Swapchain lifecycle, `ReadbackShm` `COHERENT_SHM` backing, and queue presentation.

use super::surface::*;
use super::*;

// ---------------------------------------------------------------------------
// Swapchain lifecycle, ReadbackShm COHERENT_SHM backing & Presentation
// ---------------------------------------------------------------------------

pub(super) struct ReadbackShmBuffer {
    pub(super) buffer_handle: HeliosHandle,
    pub(super) memory_handle: HeliosHandle,
    pub(super) byte_len: usize,
}

pub(super) struct IcdSwapchain {
    pub(super) dev: Arc<IcdDeviceInner>,
    pub(super) swapchain_handle: HeliosHandle,
    pub(super) image_handles: Vec<HeliosHandle>,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) vk_format: i32,
    pub(super) timeline_sync_slot: u16,
    pub(super) present_id_sync_slot: u16,
    pub(super) policy: PresentPolicy,
    pub(super) direct_present_capable: bool,
    pub(super) target: SurfaceTarget,
    pub(super) readback_shm: Option<ReadbackShmBuffer>,
    pub(super) readback_staging: Mutex<Vec<u8>>,
    pub(super) pacer: Mutex<FramePacer>,
    pub(super) hybrid: Mutex<HybridPromoteState>,
    pub(super) presenter: Mutex<PlatformPresenter>,
}

pub(super) enum PlatformPresenter {
    None,
    #[cfg(target_os = "linux")]
    Wayland(linux_wayland::WaylandPresenter),
    #[cfg(target_os = "linux")]
    Xcb(linux_xcb::XcbPresenter),
    #[cfg(target_os = "windows")]
    Win32(win32::Win32Presenter),
}

impl PlatformPresenter {
    fn from_target(target: SurfaceTarget, use_alpha: bool) -> Self {
        #[cfg(not(target_os = "linux"))]
        let _ = use_alpha;
        match target {
            SurfaceTarget::Headless => Self::None,
            #[cfg(target_os = "linux")]
            SurfaceTarget::Wayland { display, surface } => Self::Wayland(
                linux_wayland::WaylandPresenter::new(display, surface, use_alpha),
            ),
            #[cfg(target_os = "linux")]
            SurfaceTarget::Xcb { connection, window } => {
                Self::Xcb(linux_xcb::XcbPresenter::new(connection, window, use_alpha))
            }
            #[cfg(target_os = "windows")]
            SurfaceTarget::Win32 { hwnd } => Self::Win32(win32::Win32Presenter::new(hwnd)),
        }
    }

    /// Returns `true` when the native presenter needs a full `0..height` frame (e.g. Frame 1,
    /// freshly resized Win32 DIB, or double-buffered Wayland/XCB surfaces).
    pub(super) fn needs_full_frame(&self) -> bool {
        match self {
            Self::None => false,
            #[cfg(target_os = "windows")]
            Self::Win32(p) => p.needs_full_frame(),
            #[cfg(not(target_os = "windows"))]
            _ => true,
        }
    }

    /// Zero-staging fast path for backends that can copy rows `[y0..y1)` straight from a validated
    /// `COHERENT_SHM` pointer into their native compositor buffer (`wl_shm` / Win32 DIB).
    ///
    /// # Safety
    /// `src_ptr` must be valid for reads of `src_len` bytes for the duration of this call.
    #[cfg_attr(
        not(any(target_os = "linux", target_os = "windows")),
        allow(unused_variables)
    )]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn present_from_raw_ptr_rect(
        &mut self,
        width: u32,
        height: u32,
        y0: u32,
        y1: u32,
        src_stride: u32,
        format: i32,
        src_ptr: *const u8,
        src_len: usize,
        cached_wb: bool,
    ) -> Option<(vk::Result, PresentTiming)> {
        if width == 0 || height == 0 {
            return Some((vk::Result::SUCCESS, PresentTiming::default()));
        }
        match self {
            #[cfg(target_os = "linux")]
            Self::Wayland(p) => {
                let _ = (y0, y1, cached_wb);
                let res = unsafe {
                    p.present_from_raw_ptr(width, height, src_stride, format, src_ptr, src_len)
                };
                Some((res, PresentTiming::default()))
            }
            #[cfg(target_os = "windows")]
            Self::Win32(p) => Some(unsafe {
                p.present_from_raw_ptr_rect(
                    width, height, y0, y1, src_stride, format, src_ptr, src_len, cached_wb,
                )
            }),
            _ => None,
        }
    }

    /// Zero-staging RLE4 present fast path decoding rows `[y0..y1)` straight into native
    /// compositor buffers (Win32 `CreateDIBSection` bits) without an intermediate 8 MiB `Vec<u8>`.
    #[cfg_attr(not(target_os = "windows"), allow(unused_variables))]
    pub(super) fn present_rle4_rect(
        &mut self,
        width: u32,
        height: u32,
        y0: u32,
        y1: u32,
        format: i32,
        encoded: &[u8],
    ) -> Option<(vk::Result, PresentTiming)> {
        if width == 0 || height == 0 {
            return Some((vk::Result::SUCCESS, PresentTiming::default()));
        }
        match self {
            Self::None => Some((vk::Result::SUCCESS, PresentTiming::default())),
            #[cfg(target_os = "windows")]
            Self::Win32(p) => Some(p.present_rle4_rect(width, height, y0, y1, format, encoded)),
            #[cfg(not(target_os = "windows"))]
            _ => None,
        }
    }

    pub(super) fn present_rle4(
        &mut self,
        width: u32,
        height: u32,
        format: i32,
        encoded: &[u8],
    ) -> Option<(vk::Result, PresentTiming)> {
        self.present_rle4_rect(width, height, 0, height, format, encoded)
    }

    pub(super) fn present(
        &mut self,
        width: u32,
        height: u32,
        src_stride: u32,
        format: i32,
        pixels: &[u8],
    ) -> (vk::Result, PresentTiming) {
        if width == 0 || height == 0 {
            return (vk::Result::SUCCESS, PresentTiming::default());
        }
        match self {
            Self::None => (vk::Result::SUCCESS, PresentTiming::default()),
            #[cfg(target_os = "linux")]
            Self::Wayland(p) => (
                p.present(width, height, src_stride, format, pixels),
                PresentTiming::default(),
            ),
            #[cfg(target_os = "linux")]
            Self::Xcb(p) => (
                p.present(width, height, src_stride, format, pixels),
                PresentTiming::default(),
            ),
            #[cfg(target_os = "windows")]
            Self::Win32(p) => p.present(width, height, src_stride, format, pixels),
        }
    }
}

impl IcdSwapchain {
    /// Executes local `ReadbackShm` presentation (identical-frame skip, RLE4-compacted SHM
    /// readback, or parallel striped BAR2 read + partial-rect `BitBlt`).
    pub(super) fn present_readback_shm(
        &self,
        dev: &Arc<IcdDeviceInner>,
        resp: &helios_proto::present::WsiPresentRespBorrowed<'_>,
        stride: u32,
        needs_full: bool,
        profile_local: bool,
    ) -> (vk::Result, PresentTiming, usize) {
        let y0 = resp.dirty_y_start.min(self.height);
        let y1 = resp.dirty_y_end.min(self.height);
        let pixel_encoding = resp.pixel_encoding;
        let shm_payload_len = resp.shm_payload_len;
        let Some(ref rb) = self.readback_shm else {
            return (vk::Result::SUCCESS, PresentTiming::default(), 0);
        };
        if y0 >= y1 && !needs_full {
            return (vk::Result::SUCCESS, PresentTiming::default(), 0);
        }
        let cached_wb = dev.transport.is_shm_cached_wb();
        // Validate & obtain raw SHM pointer under `dev.memory.lock()`,
        // then DROP `dev.memory.lock()` BEFORE calling into Wayland/Win32 IPC!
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

fn swapchain_map() -> &'static Mutex<HashMap<u64, Arc<IcdSwapchain>>> {
    static MAP: OnceLock<Mutex<HashMap<u64, Arc<IcdSwapchain>>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

pub(super) fn get_swapchain(sc: vk::SwapchainKHR) -> Option<Arc<IcdSwapchain>> {
    swapchain_map().lock().get(&sc.as_raw()).cloned()
}

/// Allocates a guest `COHERENT_SHM` `VkBuffer` for `ReadbackShm` (0 host `memcpy`, fits 1080p/4K).
fn try_alloc_readback_shm_buffer(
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

    // Register the SHM memory slice, create transfer-dst buffer, and bind on Queue 0.
    // Verify all 3 sends succeed and stamp `(origin_queue, origin_seq)` on both handles so
    // cross-queue `vkQueuePresentKHR` calls strictly synchronize before host readback!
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

pub(super) fn choose_initial_present_mode(
    target: SurfaceTarget,
    policy: PresentPolicy,
    has_readback_shm: bool,
) -> PresentMode {
    if matches!(target, SurfaceTarget::Headless) || policy == PresentPolicy::Direct {
        return PresentMode::DirectZeroCopy;
    }
    if policy == PresentPolicy::Tcp {
        return PresentMode::ReadbackStream;
    }
    if has_readback_shm {
        PresentMode::ReadbackShm
    } else {
        PresentMode::ReadbackStream
    }
}

fn cleanup_swapchain_allocations(
    dev: &Arc<IcdDeviceInner>,
    sc_handle: HeliosHandle,
    image_handles: &[HeliosHandle],
    readback_shm: Option<&ReadbackShmBuffer>,
) {
    if let Some(rb) = readback_shm {
        let mut wb = BinWriter::with_capacity(16);
        DestroyHandleReq {
            handle: rb.buffer_handle,
        }
        .encode(&mut wb);
        let _ = dev.transport.send_async_on_queue(
            0,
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
            .send_async_on_queue(0, OP_VK_FREE_MEMORY, 0, dev.context_id, wm.as_slice())
            .unwrap_or((0, 0));
        dev.memory.lock().free_memory(rb.memory_handle, mq, mseq);
        let mut h = dev.handles.lock();
        h.free_quarantined(HandleType::Buffer, rb.buffer_handle, mq, mseq);
        h.free_quarantined(HandleType::DeviceMemory, rb.memory_handle, mq, mseq);
    }
    let mut h = dev.handles.lock();
    for &img in image_handles {
        h.free_quarantined(HandleType::Image, img, 0, 0);
    }
    h.free_quarantined(HandleType::Swapchain, sc_handle, 0, 0);
}

pub(crate) unsafe extern "system" fn vk_create_swapchain_khr(
    device: vk::Device,
    p_create_info: *const vk::SwapchainCreateInfoKHR<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_swapchain: *mut vk::SwapchainKHR,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_swapchain.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let Some(target) = (unsafe { inspect_surface(ci.surface) }) else {
            return vk::Result::ERROR_SURFACE_LOST_KHR;
        };
        let width = ci.image_extent.width;
        let height = ci.image_extent.height;
        if width == 0 || height == 0 || width == u32::MAX || height == u32::MAX {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let image_count = ci.min_image_count.clamp(2, 8) as usize;
        let policy = configured_present_policy();

        let (sc_handle, image_handles) = {
            let mut h = dev.handles.lock();
            let Some(sc_h) = h.alloc(HandleType::Swapchain, |q| dev.transport.consumed_cmd_seq(q))
            else {
                return vk::Result::ERROR_OUT_OF_HOST_MEMORY;
            };
            let mut imgs = Vec::with_capacity(image_count);
            for _ in 0..image_count {
                let Some(img_h) = h.alloc(HandleType::Image, |q| dev.transport.consumed_cmd_seq(q))
                else {
                    for prev in imgs {
                        h.free_quarantined(HandleType::Image, prev, 0, 0);
                    }
                    h.free_quarantined(HandleType::Swapchain, sc_h, 0, 0);
                    return vk::Result::ERROR_OUT_OF_HOST_MEMORY;
                };
                imgs.push(img_h);
            }
            (sc_h, imgs)
        };

        let readback_shm = if !matches!(target, SurfaceTarget::Headless)
            && policy != PresentPolicy::Direct
            && policy != PresentPolicy::Tcp
        {
            try_alloc_readback_shm_buffer(&dev, width, height, ci.image_format.as_raw())
        } else {
            None
        };
        let initial_mode = choose_initial_present_mode(target, policy, readback_shm.is_some());

        let view_formats: Vec<i32> = unsafe {
            find_pnext_const::<vk::ImageFormatListCreateInfo<'_>>(
                ci.p_next,
                vk::StructureType::IMAGE_FORMAT_LIST_CREATE_INFO,
            )
            .map(|fl| {
                if fl.view_format_count > 0 && !fl.p_view_formats.is_null() {
                    slice::from_raw_parts(fl.p_view_formats, fl.view_format_count as usize)
                        .iter()
                        .map(|f| f.as_raw())
                        .collect()
                } else {
                    Vec::new()
                }
            })
            .unwrap_or_default()
        };

        let req = WsiCreateSwapchainReq {
            swapchain_handle: sc_handle,
            old_swapchain: HeliosHandle(ci.old_swapchain.as_raw()),
            image_handles: image_handles.clone(),
            width,
            height,
            vk_format: ci.image_format.as_raw(),
            image_usage: ci.image_usage.as_raw(),
            present_mode_vk: ci.present_mode.as_raw(),
            helios_present_mode: initial_mode,
            view_formats,
        };
        let mut w = BinWriter::with_capacity(128);
        if req.encode(&mut w).is_err() {
            cleanup_swapchain_allocations(&dev, sc_handle, &image_handles, readback_shm.as_ref());
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let Ok((_, resp_bytes)) = dev.transport.call_sync_on_queue(
            0,
            OP_WSI_CREATE_SWAPCHAIN,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            cleanup_swapchain_allocations(&dev, sc_handle, &image_handles, readback_shm.as_ref());
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let mut r = BinReader::new(&resp_bytes);
        let Ok(resp) = WsiCreateSwapchainResp::decode(&mut r) else {
            cleanup_swapchain_allocations(&dev, sc_handle, &image_handles, readback_shm.as_ref());
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        let vk_res = vk::Result::from_raw(resp.vk_result);
        if vk_res != vk::Result::SUCCESS {
            cleanup_swapchain_allocations(&dev, sc_handle, &image_handles, readback_shm.as_ref());
            return vk_res;
        }

        let use_alpha = ci.composite_alpha == vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED;
        let sc = Arc::new(IcdSwapchain {
            dev,
            swapchain_handle: sc_handle,
            image_handles,
            width,
            height,
            vk_format: ci.image_format.as_raw(),
            timeline_sync_slot: resp.timeline_sync_slot,
            present_id_sync_slot: resp.present_id_sync_slot,
            policy,
            direct_present_capable: resp.direct_present_capable,
            target,
            readback_shm,
            readback_staging: Mutex::new(Vec::new()),
            pacer: Mutex::new(FramePacer::new(
                image_count,
                ci.present_mode,
                max_frames_in_flight(),
            )),
            hybrid: Mutex::new(HybridPromoteState {
                currently_direct: initial_mode == PresentMode::DirectZeroCopy,
                consecutive_matches: 0,
            }),
            presenter: Mutex::new(PlatformPresenter::from_target(target, use_alpha)),
        });

        swapchain_map().lock().insert(sc_handle.raw(), sc);
        // SAFETY: `p_swapchain` checked non-null above.
        unsafe {
            *p_swapchain = vk::SwapchainKHR::from_raw(sc_handle.raw());
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_destroy_swapchain_khr(
    device: vk::Device,
    swapchain: vk::SwapchainKHR,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        if swapchain == vk::SwapchainKHR::null() {
            return;
        }
        let Some(sc) = swapchain_map().lock().remove(&swapchain.as_raw()) else {
            return;
        };
        // SAFETY: `device` is valid or we fall back to `sc.dev`.
        let dev = unsafe { device_inner_from_vk(device) }.unwrap_or_else(|| sc.dev.clone());
        let mut deps = vec![sc.swapchain_handle];
        if let Some(ref rb) = sc.readback_shm {
            deps.push(rb.buffer_handle);
            deps.push(rb.memory_handle);
        }
        crate::vk13::ensure_deps_on_queue(&dev, 0, &deps);
        let mut w = BinWriter::with_capacity(16);
        WsiDestroySwapchainReq {
            swapchain_handle: sc.swapchain_handle,
        }
        .encode(&mut w);
        let (q, seq) = dev
            .transport
            .send_async_on_queue(0, OP_WSI_DESTROY_SWAPCHAIN, 0, dev.context_id, w.as_slice())
            .unwrap_or((0, 0));

        if let Some(ref rb) = sc.readback_shm {
            let mut wb = BinWriter::with_capacity(16);
            DestroyHandleReq {
                handle: rb.buffer_handle,
            }
            .encode(&mut wb);
            let _ = dev.transport.send_async_on_queue(
                q,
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
                .send_async_on_queue(q, OP_VK_FREE_MEMORY, 0, dev.context_id, wm.as_slice())
                .unwrap_or((q, seq));
            dev.memory.lock().free_memory(rb.memory_handle, mq, mseq);
            let mut h = dev.handles.lock();
            h.free_quarantined(HandleType::Buffer, rb.buffer_handle, mq, mseq);
            h.free_quarantined(HandleType::DeviceMemory, rb.memory_handle, mq, mseq);
        }

        let mut h = dev.handles.lock();
        for &img in &sc.image_handles {
            h.free_quarantined(HandleType::Image, img, q, seq);
        }
        h.free_quarantined(HandleType::Swapchain, sc.swapchain_handle, q, seq);
    });
}

pub(crate) unsafe extern "system" fn vk_get_swapchain_images_khr(
    device: vk::Device,
    swapchain: vk::SwapchainKHR,
    p_swapchain_image_count: *mut u32,
    p_swapchain_images: *mut vk::Image,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        // SAFETY: `device` verified non-null dispatchable handle.
        if unsafe { device_inner_from_vk(device).is_none() } {
            return vk::Result::ERROR_DEVICE_LOST;
        }
        let Some(sc) = get_swapchain(swapchain) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        let handles: Vec<vk::Image> = sc
            .image_handles
            .iter()
            .map(|h| vk::Image::from_raw(h.raw()))
            .collect();
        // SAFETY: Output pointers validated by `enumerate_slice`.
        unsafe { enumerate_slice(&handles, p_swapchain_image_count, p_swapchain_images) }
    })
}

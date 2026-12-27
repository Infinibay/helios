//! Swapchain lifecycle, `ReadbackShm` `COHERENT_SHM` backing, and queue presentation.

use super::readback_shm::*;
use super::surface::*;
use super::*;

// ---------------------------------------------------------------------------
// Swapchain lifecycle & PlatformPresenter
// ---------------------------------------------------------------------------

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
    /// Up to 2 `COHERENT_SHM` readback buffers enabling 2-slot pipelined async `ReadbackShm`.
    pub(super) readback_shm_slots: Vec<ReadbackShmBuffer>,
    pub(super) readback_pipeline: Mutex<ReadbackPipelineState>,
    pub(super) readback_staging: Mutex<Vec<u8>>,
    pub(super) pacer: Mutex<FramePacer>,
    pub(super) hybrid: Mutex<HybridPromoteState>,
    pub(super) presenter: Mutex<PlatformPresenter>,
    /// Last Win32 hardware cursor state `(visible, hcursor)` forwarded during `DirectZeroCopy`.
    #[cfg(target_os = "windows")]
    pub(super) last_cursor: Mutex<Option<(bool, usize)>>,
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

    /// Forces the next `ReadbackShm` present to upload a full `0..height` frame (e.g. after
    /// `Hybrid` demotion `DirectZeroCopy -> ReadbackShm` on Alt-Tab / un-fullscreen).
    pub(super) fn invalidate_for_full_frame(&mut self) {
        #[cfg(target_os = "windows")]
        if let Self::Win32(p) = self {
            p.invalidate_for_full_frame();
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

fn swapchain_map() -> &'static Mutex<HashMap<u64, Arc<IcdSwapchain>>> {
    static MAP: OnceLock<Mutex<HashMap<u64, Arc<IcdSwapchain>>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

pub(super) fn get_swapchain(sc: vk::SwapchainKHR) -> Option<Arc<IcdSwapchain>> {
    swapchain_map().lock().get(&sc.as_raw()).cloned()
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
    readback_shm_slots: &[ReadbackShmBuffer],
) {
    destroy_readback_shm_slots(dev, 0, 0, readback_shm_slots);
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

        let readback_shm_slots = if !matches!(target, SurfaceTarget::Headless)
            && policy != PresentPolicy::Direct
            && policy != PresentPolicy::Tcp
        {
            let desired = if dev.transport.is_shm_cached_wb() {
                2
            } else {
                1
            };
            try_alloc_readback_shm_slots(&dev, width, height, ci.image_format.as_raw(), desired)
        } else {
            Vec::new()
        };
        let initial_mode =
            choose_initial_present_mode(target, policy, !readback_shm_slots.is_empty());
        let allow_direct_export = matches!(policy, PresentPolicy::Direct | PresentPolicy::Hybrid);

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
            allow_direct_export,
        };
        let mut w = BinWriter::with_capacity(128);
        if req.encode(&mut w).is_err() {
            cleanup_swapchain_allocations(&dev, sc_handle, &image_handles, &readback_shm_slots);
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let Ok((_, resp_bytes)) = dev.transport.call_sync_on_queue(
            0,
            OP_WSI_CREATE_SWAPCHAIN,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            cleanup_swapchain_allocations(&dev, sc_handle, &image_handles, &readback_shm_slots);
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let mut r = BinReader::new(&resp_bytes);
        let Ok(resp) = WsiCreateSwapchainResp::decode(&mut r) else {
            cleanup_swapchain_allocations(&dev, sc_handle, &image_handles, &readback_shm_slots);
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        let vk_res = vk::Result::from_raw(resp.vk_result);
        if vk_res != vk::Result::SUCCESS {
            cleanup_swapchain_allocations(&dev, sc_handle, &image_handles, &readback_shm_slots);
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
            readback_shm_slots,
            readback_pipeline: Mutex::new(ReadbackPipelineState::default()),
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
            #[cfg(target_os = "windows")]
            last_cursor: Mutex::new(None),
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
        // Wait for any in-flight 2-slot pipelined async GPU readback copy to complete before
        // destroying its backing `VkBuffer` / `VkDeviceMemory` (prevents host UAF on resize/exit).
        sc.drain_pending_readback(&dev, false, Duration::from_millis(500));
        let mut deps = vec![sc.swapchain_handle];
        for rb in &sc.readback_shm_slots {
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

        destroy_readback_shm_slots(&dev, q, seq, &sc.readback_shm_slots);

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

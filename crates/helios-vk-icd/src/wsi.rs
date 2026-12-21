//! Cross-OS Window System Integration (WSI), Zero-Copy Present, `ReadbackShm`,
//! Hybrid Present, and Host-Driven Frame Pacing (`FIFO` / `FIFO_RELAXED` / `MAILBOX` / `IMMEDIATE`
//! + VRR, `VK_KHR_present_id`, `VK_KHR_present_wait`, `VK_GOOGLE_display_timing`, Spec 04).
//!
//! Zero hard GUI link dependencies:
//! - Linux Wayland: dynamic `dlopen("libwayland-client.so.0")` + `memfd_create` `wl_shm`
//! - Linux XCB / Xlib: dynamic `dlopen("libxcb.so.1")` (`xcb_put_image` strip-chunked) +
//!   optional `dlopen("libX11-xcb.so.1")` bridge
//! - Windows: `user32.dll` / `gdi32.dll` persistent top-down 32bpp `CreateDIBSection` + `BitBlt`
//!   (with `StretchDIBits` fallback)
//! - Headless / Fullscreen / `HELIOS_PRESENT_MODE=direct`: `PresentMode::DirectZeroCopy`

use ash::vk::{self, Handle};
use helios_proto::codec::{BinReader, BinWriter};
use helios_proto::handle::{HandleType, HeliosHandle};
use helios_proto::opcodes::{
    OP_VK_BIND_BUFFER_MEMORY2, OP_VK_CREATE_BUFFER, OP_VK_DESTROY_BUFFER, OP_VK_FREE_MEMORY,
    OP_VK_REGISTER_SHM_MEMORY, OP_WSI_ACQUIRE_SYNC, OP_WSI_CREATE_SWAPCHAIN,
    OP_WSI_DESTROY_SWAPCHAIN, OP_WSI_PRESENT, OP_WSI_WAIT_FOR_PRESENT,
};
use helios_proto::present::{
    PresentMode, WsiAcquireSyncReq, WsiCreateSwapchainReq, WsiCreateSwapchainResp,
    WsiDestroySwapchainReq, WsiPresentReq, WsiPresentResp, WsiWaitForPresentReq,
};
use helios_proto::vulkan::{
    BindMemoryBatchReq, BindMemoryEntry, CreateBufferReq, DestroyHandleReq, RegisterShmMemoryReq,
    VkResultResp,
};
use helios_shm::layout::{FLAG_END_OF_FRAME, PACING_FLAG_CLIENT_VRR_ENABLED};
use parking_lot::Mutex;
use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::ptr;
use std::slice;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use crate::{
    device_inner_from_vk, ffi_guard, find_pnext_const, physical_device_queue_family_count,
    queue_ref_from_vk, IcdDeviceInner,
};

// ---------------------------------------------------------------------------
// Advertised WSI extensions
// ---------------------------------------------------------------------------

pub(crate) const INSTANCE_EXTENSIONS: &[(&str, u32)] = &[
    ("VK_KHR_surface", 25),
    ("VK_EXT_headless_surface", 1),
    ("VK_KHR_get_surface_capabilities2", 1),
    #[cfg(target_os = "linux")]
    ("VK_KHR_wayland_surface", 6),
    #[cfg(target_os = "linux")]
    ("VK_KHR_xcb_surface", 6),
    #[cfg(target_os = "linux")]
    ("VK_KHR_xlib_surface", 6),
    #[cfg(target_os = "windows")]
    ("VK_KHR_win32_surface", 6),
];

pub(crate) const DEVICE_EXTENSIONS: &[(&str, u32)] = &[
    ("VK_KHR_swapchain", 70),
    ("VK_KHR_present_id", 1),
    ("VK_KHR_present_wait", 1),
    ("VK_GOOGLE_display_timing", 1),
];

const SUPPORTED_FORMATS: &[vk::SurfaceFormatKHR] = &[
    vk::SurfaceFormatKHR {
        format: vk::Format::B8G8R8A8_SRGB,
        color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
    },
    vk::SurfaceFormatKHR {
        format: vk::Format::B8G8R8A8_UNORM,
        color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
    },
    vk::SurfaceFormatKHR {
        format: vk::Format::R8G8B8A8_SRGB,
        color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
    },
    vk::SurfaceFormatKHR {
        format: vk::Format::R8G8B8A8_UNORM,
        color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
    },
];

const SUPPORTED_PRESENT_MODES: &[vk::PresentModeKHR] = &[
    vk::PresentModeKHR::FIFO,
    vk::PresentModeKHR::MAILBOX,
    vk::PresentModeKHR::IMMEDIATE,
    vk::PresentModeKHR::FIFO_RELAXED,
];

// ---------------------------------------------------------------------------
// Proc-address lookup
// ---------------------------------------------------------------------------

pub(crate) fn get_instance_proc_addr(name: &str) -> *mut c_void {
    match name {
        "vkDestroySurfaceKHR" => vk_destroy_surface_khr as *mut c_void,
        "vkGetPhysicalDeviceSurfaceSupportKHR" => {
            vk_get_physical_device_surface_support_khr as *mut c_void
        }
        "vkGetPhysicalDeviceSurfaceCapabilitiesKHR" => {
            vk_get_physical_device_surface_capabilities_khr as *mut c_void
        }
        "vkGetPhysicalDeviceSurfaceCapabilities2KHR" => {
            vk_get_physical_device_surface_capabilities2_khr as *mut c_void
        }
        "vkGetPhysicalDeviceSurfaceFormatsKHR" => {
            vk_get_physical_device_surface_formats_khr as *mut c_void
        }
        "vkGetPhysicalDeviceSurfaceFormats2KHR" => {
            vk_get_physical_device_surface_formats2_khr as *mut c_void
        }
        "vkGetPhysicalDeviceSurfacePresentModesKHR" => {
            vk_get_physical_device_surface_present_modes_khr as *mut c_void
        }
        "vkCreateHeadlessSurfaceEXT" => vk_create_headless_surface_ext as *mut c_void,
        #[cfg(target_os = "linux")]
        "vkCreateWaylandSurfaceKHR" => vk_create_wayland_surface_khr as *mut c_void,
        #[cfg(target_os = "linux")]
        "vkGetPhysicalDeviceWaylandPresentationSupportKHR" => {
            vk_get_physical_device_wayland_presentation_support_khr as *mut c_void
        }
        #[cfg(target_os = "linux")]
        "vkCreateXcbSurfaceKHR" => vk_create_xcb_surface_khr as *mut c_void,
        #[cfg(target_os = "linux")]
        "vkGetPhysicalDeviceXcbPresentationSupportKHR" => {
            vk_get_physical_device_xcb_presentation_support_khr as *mut c_void
        }
        #[cfg(target_os = "linux")]
        "vkCreateXlibSurfaceKHR" => vk_create_xlib_surface_khr as *mut c_void,
        #[cfg(target_os = "linux")]
        "vkGetPhysicalDeviceXlibPresentationSupportKHR" => {
            vk_get_physical_device_xlib_presentation_support_khr as *mut c_void
        }
        #[cfg(target_os = "windows")]
        "vkCreateWin32SurfaceKHR" => vk_create_win32_surface_khr as *mut c_void,
        #[cfg(target_os = "windows")]
        "vkGetPhysicalDeviceWin32PresentationSupportKHR" => {
            vk_get_physical_device_win32_presentation_support_khr as *mut c_void
        }
        _ => ptr::null_mut(),
    }
}

pub(crate) fn get_device_proc_addr(name: &str) -> *mut c_void {
    match name {
        "vkCreateSwapchainKHR" => vk_create_swapchain_khr as *mut c_void,
        "vkDestroySwapchainKHR" => vk_destroy_swapchain_khr as *mut c_void,
        "vkGetSwapchainImagesKHR" => vk_get_swapchain_images_khr as *mut c_void,
        "vkAcquireNextImageKHR" => vk_acquire_next_image_khr as *mut c_void,
        "vkAcquireNextImage2KHR" => vk_acquire_next_image2_khr as *mut c_void,
        "vkQueuePresentKHR" => vk_queue_present_khr as *mut c_void,
        "vkWaitForPresentKHR" => vk_wait_for_present_khr as *mut c_void,
        "vkGetRefreshCycleDurationGOOGLE" => vk_get_refresh_cycle_duration_google as *mut c_void,
        "vkGetPastPresentationTimingGOOGLE" => {
            vk_get_past_presentation_timing_google as *mut c_void
        }
        _ => ptr::null_mut(),
    }
}

// ---------------------------------------------------------------------------
// Khronos ICD loader VkIcdSurface* ABI (vulkan/vk_icd.h)
// ---------------------------------------------------------------------------

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const VK_ICD_WSI_PLATFORM_XLIB: u32 = 0;
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const VK_ICD_WSI_PLATFORM_WAYLAND: u32 = 1;
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
const VK_ICD_WSI_PLATFORM_WIN32: u32 = 2;
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const VK_ICD_WSI_PLATFORM_XCB: u32 = 3;
const VK_ICD_WSI_PLATFORM_HEADLESS: u32 = 9;

#[repr(C)]
#[derive(Clone, Copy)]
struct VkIcdSurfaceBase {
    platform: u32,
}

#[repr(C)]
struct VkIcdSurfaceHeadless {
    base: VkIcdSurfaceBase,
}

#[cfg(target_os = "linux")]
#[repr(C)]
struct VkIcdSurfaceWayland {
    base: VkIcdSurfaceBase,
    display: *mut vk::wl_display,
    surface: *mut vk::wl_surface,
}

#[cfg(target_os = "linux")]
#[repr(C)]
struct VkIcdSurfaceXcb {
    base: VkIcdSurfaceBase,
    connection: *mut vk::xcb_connection_t,
    window: vk::xcb_window_t,
}

#[cfg(target_os = "linux")]
#[repr(C)]
struct VkIcdSurfaceXlib {
    base: VkIcdSurfaceBase,
    dpy: *mut vk::Display,
    window: vk::Window,
}

#[cfg(target_os = "windows")]
#[repr(C)]
struct VkIcdSurfaceWin32 {
    base: VkIcdSurfaceBase,
    #[allow(dead_code)]
    hinstance: vk::HINSTANCE,
    hwnd: vk::HWND,
}

fn owned_surfaces() -> &'static Mutex<HashMap<u64, u32>> {
    static SURFACES: OnceLock<Mutex<HashMap<u64, u32>>> = OnceLock::new();
    SURFACES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn register_surface<T>(boxed: Box<T>, platform: u32) -> vk::SurfaceKHR {
    let raw = Box::into_raw(boxed) as usize as u64;
    owned_surfaces().lock().insert(raw, platform);
    vk::SurfaceKHR::from_raw(raw)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SurfaceTarget {
    Headless,
    #[cfg(target_os = "linux")]
    Wayland {
        display: usize,
        surface: usize,
    },
    #[cfg(target_os = "linux")]
    Xcb {
        connection: usize,
        window: u32,
    },
    #[cfg(target_os = "windows")]
    Win32 {
        hwnd: isize,
    },
}

/// Reads the Khronos `VkIcdSurface*` header from either an ICD-allocated or loader-allocated `VkSurfaceKHR`.
///
/// # Safety
/// `surface` must be `VK_NULL_HANDLE` or a valid `VkIcdSurface*` pointer.
unsafe fn inspect_surface(surface: vk::SurfaceKHR) -> Option<SurfaceTarget> {
    let raw = surface.as_raw() as usize;
    if raw == 0 {
        return None;
    }
    // SAFETY: Per Khronos Loader-ICD ABI, every non-null `VkSurfaceKHR` begins with `VkIcdSurfaceBase`.
    let base = unsafe { *(raw as *const VkIcdSurfaceBase) };
    match base.platform {
        VK_ICD_WSI_PLATFORM_HEADLESS => Some(SurfaceTarget::Headless),
        #[cfg(target_os = "linux")]
        VK_ICD_WSI_PLATFORM_WAYLAND => {
            // SAFETY: Platform tag guarantees `VkIcdSurfaceWayland` layout.
            let s = unsafe { &*(raw as *const VkIcdSurfaceWayland) };
            if s.display.is_null() || s.surface.is_null() {
                None
            } else {
                Some(SurfaceTarget::Wayland {
                    display: s.display as usize,
                    surface: s.surface as usize,
                })
            }
        }
        #[cfg(target_os = "linux")]
        VK_ICD_WSI_PLATFORM_XCB => {
            // SAFETY: Platform tag guarantees `VkIcdSurfaceXcb` layout.
            let s = unsafe { &*(raw as *const VkIcdSurfaceXcb) };
            if s.connection.is_null() || s.window == 0 {
                None
            } else {
                Some(SurfaceTarget::Xcb {
                    connection: s.connection as usize,
                    window: s.window,
                })
            }
        }
        #[cfg(target_os = "linux")]
        VK_ICD_WSI_PLATFORM_XLIB => {
            // SAFETY: Platform tag guarantees `VkIcdSurfaceXlib` layout.
            let s = unsafe { &*(raw as *const VkIcdSurfaceXlib) };
            if s.dpy.is_null() || s.window == 0 {
                return None;
            }
            let conn = linux_xcb::xlib_to_xcb_connection(s.dpy)?;
            Some(SurfaceTarget::Xcb {
                connection: conn as usize,
                window: s.window as u32,
            })
        }
        #[cfg(target_os = "windows")]
        VK_ICD_WSI_PLATFORM_WIN32 => {
            // SAFETY: Platform tag guarantees `VkIcdSurfaceWin32` layout.
            let s = unsafe { &*(raw as *const VkIcdSurfaceWin32) };
            if s.hwnd == 0 {
                None
            } else {
                Some(SurfaceTarget::Win32 { hwnd: s.hwnd })
            }
        }
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresentPolicy {
    Direct,
    Hybrid,
    Readback,
    Tcp,
}

fn configured_present_policy() -> PresentPolicy {
    match std::env::var("HELIOS_PRESENT_MODE")
        .unwrap_or_else(|_| "hybrid".to_owned())
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "direct" => PresentPolicy::Direct,
        "readback" => PresentPolicy::Readback,
        "tcp" | "stream" => PresentPolicy::Tcp,
        _ => PresentPolicy::Hybrid,
    }
}

fn max_frames_in_flight() -> u64 {
    std::env::var("HELIOS_MAX_FRAMES_IN_FLIGHT")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(2)
        .clamp(1, 3)
}

// ---------------------------------------------------------------------------
// Frame Pacing State Machine (`FIFO` / `FIFO_RELAXED` / `MAILBOX` / `IMMEDIATE` + VRR)
// ---------------------------------------------------------------------------

/// Pure-logic host-driven frame pacer enforcing slot availability & VSync/VRR deadlines.
pub struct FramePacer {
    pub image_count: usize,
    pub present_mode: vk::PresentModeKHR,
    pub max_in_flight: u64,
    pub next_frame_seq: u64,
    pub next_cursor: usize,
    pub slot_busy_until: [u64; 8],
    pub slot_acquired: [bool; 8],
    pub last_acquire_at: Option<Instant>,
    pub past_timings: VecDeque<vk::PastPresentationTimingGOOGLE>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcquireDecision {
    Ready { image_index: u32 },
    Wait { sleep_hint: Duration },
    NotReady,
    TimedOut,
}

impl FramePacer {
    pub fn new(image_count: usize, present_mode: vk::PresentModeKHR, max_in_flight: u64) -> Self {
        Self {
            image_count: image_count.clamp(2, 8),
            present_mode,
            max_in_flight: max_in_flight.clamp(1, 3),
            next_frame_seq: 1,
            next_cursor: 0,
            slot_busy_until: [0; 8],
            slot_acquired: [false; 8],
            last_acquire_at: None,
            past_timings: VecDeque::with_capacity(16),
        }
    }

    /// Evaluates whether an image slot can be acquired at `now` given the host's mirrored
    /// `timeline_counter` (`HostStatusBlock::sync_slots[timeline_sync_slot]`), `target_refresh_mhz`,
    /// `encoder_queue_depth`, `last_encode_us`, `pacing_phase_offset_ns`, and caller `deadline`.
    #[allow(clippy::too_many_arguments)]
    pub fn poll_acquire(
        &mut self,
        now: Instant,
        deadline: Option<Instant>,
        timeout_is_zero: bool,
        timeline_counter: u64,
        target_refresh_mhz: u32,
        encoder_queue_depth: u32,
        last_encode_us: u32,
        pacing_phase_offset_ns: i64,
        vrr_enabled: bool,
    ) -> AcquireDecision {
        // 1. Find a free image slot that is NOT currently acquired AND whose encode_done_val
        // (`2 * frame_seq`) has passed, so the same image is NEVER returned twice before present!
        let mut chosen = None;
        for step in 0..self.image_count {
            let idx = (self.next_cursor + step) % self.image_count;
            if !self.slot_acquired[idx] && timeline_counter >= self.slot_busy_until[idx] {
                chosen = Some(idx);
                break;
            }
        }

        let completed_frames = timeline_counter / 2;
        let in_flight = self
            .next_frame_seq
            .saturating_sub(1)
            .saturating_sub(completed_frames);

        // Enforce in-flight latency cap for FIFO / FIFO_RELAXED (MAILBOX supersedes old frames).
        let backpressured = chosen.is_none()
            || (matches!(
                self.present_mode,
                vk::PresentModeKHR::FIFO | vk::PresentModeKHR::FIFO_RELAXED
            ) && in_flight >= self.max_in_flight);

        if backpressured {
            if timeout_is_zero {
                return AcquireDecision::NotReady;
            }
            if let Some(dl) = deadline {
                if now >= dl {
                    return AcquireDecision::TimedOut;
                }
            }
            return AcquireDecision::Wait {
                sleep_hint: Duration::from_micros(250),
            };
        }

        // 2. Apply VSync deadline for FIFO / FIFO_RELAXED (unless VRR or uncapped modes).
        if matches!(
            self.present_mode,
            vk::PresentModeKHR::FIFO | vk::PresentModeKHR::FIFO_RELAXED
        ) && !vrr_enabled
        {
            let refresh_mhz = if target_refresh_mhz == 0 {
                60_000
            } else {
                target_refresh_mhz.clamp(1_000, 500_000)
            };
            let base_interval_ns = 1_000_000_000_000u64 / (refresh_mhz as u64);
            let phase_adj = pacing_phase_offset_ns.clamp(-2_000_000, 2_000_000);
            let queue_stretch_ns = if encoder_queue_depth >= 2 {
                (last_encode_us as u64).saturating_mul(500)
            } else {
                0
            };
            let interval_ns = (base_interval_ns as i64)
                .saturating_add(phase_adj)
                .saturating_add(queue_stretch_ns as i64)
                .max(1_000_000) as u64;

            if let Some(prev) = self.last_acquire_at {
                let target_at = prev + Duration::from_nanos(interval_ns);
                if now < target_at {
                    if timeout_is_zero {
                        return AcquireDecision::NotReady;
                    }
                    if let Some(dl) = deadline {
                        if now >= dl {
                            return AcquireDecision::TimedOut;
                        }
                        let rem_target = target_at.saturating_duration_since(now);
                        let rem_dl = dl.saturating_duration_since(now);
                        return AcquireDecision::Wait {
                            sleep_hint: rem_target.min(rem_dl),
                        };
                    }
                    return AcquireDecision::Wait {
                        sleep_hint: target_at.saturating_duration_since(now),
                    };
                }
            }
        }

        let idx = chosen.expect("checked above");
        self.slot_acquired[idx] = true;
        self.next_cursor = (idx + 1) % self.image_count;
        self.last_acquire_at = Some(now);
        AcquireDecision::Ready {
            image_index: idx as u32,
        }
    }

    /// Marks `image_index` busy until `signal_timeline_value = 2 * frame_seq` and releases its acquired bit.
    pub fn record_present(&mut self, image_index: u32, present_id: u32, timestamp_ns: u64) -> u64 {
        let seq = self.next_frame_seq;
        self.next_frame_seq = self.next_frame_seq.wrapping_add(1).max(1);
        let idx = (image_index as usize) % self.image_count;
        self.slot_acquired[idx] = false;
        self.slot_busy_until[idx] = seq.saturating_mul(2);
        if self.past_timings.len() >= 16 {
            self.past_timings.pop_front();
        }
        self.past_timings.push_back(vk::PastPresentationTimingGOOGLE {
            present_id,
            desired_present_time: timestamp_ns,
            actual_present_time: timestamp_ns,
            earliest_present_time: timestamp_ns,
            present_margin: 0,
        });
        seq
    }
}

/// 3-frame debounced fullscreen promotion/demotion tracker for `HybridPresent`.
#[derive(Debug, Default)]
pub struct HybridPromoteState {
    pub currently_direct: bool,
    consecutive_matches: u8,
}

impl HybridPromoteState {
    pub fn update(&mut self, wants_direct: bool) -> bool {
        if wants_direct == self.currently_direct {
            self.consecutive_matches = 0;
        } else {
            self.consecutive_matches = self.consecutive_matches.saturating_add(1);
            if self.consecutive_matches >= 3 {
                self.currently_direct = wants_direct;
                self.consecutive_matches = 0;
            }
        }
        self.currently_direct
    }
}

// ---------------------------------------------------------------------------
// Surface creation & destruction
// ---------------------------------------------------------------------------

unsafe extern "system" fn vk_create_headless_surface_ext(
    _instance: vk::Instance,
    p_create_info: *const vk::HeadlessSurfaceCreateInfoEXT<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_surface: *mut vk::SurfaceKHR,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if p_create_info.is_null() || p_surface.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let surface = Box::new(VkIcdSurfaceHeadless {
            base: VkIcdSurfaceBase {
                platform: VK_ICD_WSI_PLATFORM_HEADLESS,
            },
        });
        // SAFETY: `p_surface` checked non-null above.
        unsafe {
            *p_surface = register_surface(surface, VK_ICD_WSI_PLATFORM_HEADLESS);
        }
        vk::Result::SUCCESS
    })
}

#[cfg(target_os = "linux")]
unsafe extern "system" fn vk_create_wayland_surface_khr(
    _instance: vk::Instance,
    p_create_info: *const vk::WaylandSurfaceCreateInfoKHR<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_surface: *mut vk::SurfaceKHR,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if p_create_info.is_null() || p_surface.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        if ci.display.is_null() || ci.surface.is_null() {
            return vk::Result::ERROR_SURFACE_LOST_KHR;
        }
        let surface = Box::new(VkIcdSurfaceWayland {
            base: VkIcdSurfaceBase {
                platform: VK_ICD_WSI_PLATFORM_WAYLAND,
            },
            display: ci.display,
            surface: ci.surface,
        });
        // SAFETY: `p_surface` checked non-null above.
        unsafe {
            *p_surface = register_surface(surface, VK_ICD_WSI_PLATFORM_WAYLAND);
        }
        vk::Result::SUCCESS
    })
}

#[cfg(target_os = "linux")]
unsafe extern "system" fn vk_create_xcb_surface_khr(
    _instance: vk::Instance,
    p_create_info: *const vk::XcbSurfaceCreateInfoKHR<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_surface: *mut vk::SurfaceKHR,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if p_create_info.is_null() || p_surface.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        if ci.connection.is_null() || ci.window == 0 {
            return vk::Result::ERROR_SURFACE_LOST_KHR;
        }
        let surface = Box::new(VkIcdSurfaceXcb {
            base: VkIcdSurfaceBase {
                platform: VK_ICD_WSI_PLATFORM_XCB,
            },
            connection: ci.connection,
            window: ci.window,
        });
        // SAFETY: `p_surface` checked non-null above.
        unsafe {
            *p_surface = register_surface(surface, VK_ICD_WSI_PLATFORM_XCB);
        }
        vk::Result::SUCCESS
    })
}

#[cfg(target_os = "linux")]
unsafe extern "system" fn vk_create_xlib_surface_khr(
    _instance: vk::Instance,
    p_create_info: *const vk::XlibSurfaceCreateInfoKHR<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_surface: *mut vk::SurfaceKHR,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if p_create_info.is_null() || p_surface.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        if ci.dpy.is_null() || ci.window == 0 {
            return vk::Result::ERROR_SURFACE_LOST_KHR;
        }
        let surface = Box::new(VkIcdSurfaceXlib {
            base: VkIcdSurfaceBase {
                platform: VK_ICD_WSI_PLATFORM_XLIB,
            },
            dpy: ci.dpy,
            window: ci.window,
        });
        // SAFETY: `p_surface` checked non-null above.
        unsafe {
            *p_surface = register_surface(surface, VK_ICD_WSI_PLATFORM_XLIB);
        }
        vk::Result::SUCCESS
    })
}

#[cfg(target_os = "windows")]
unsafe extern "system" fn vk_create_win32_surface_khr(
    _instance: vk::Instance,
    p_create_info: *const vk::Win32SurfaceCreateInfoKHR<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_surface: *mut vk::SurfaceKHR,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if p_create_info.is_null() || p_surface.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        if ci.hwnd == 0 {
            return vk::Result::ERROR_SURFACE_LOST_KHR;
        }
        let surface = Box::new(VkIcdSurfaceWin32 {
            base: VkIcdSurfaceBase {
                platform: VK_ICD_WSI_PLATFORM_WIN32,
            },
            hinstance: ci.hinstance,
            hwnd: ci.hwnd,
        });
        // SAFETY: `p_surface` checked non-null above.
        unsafe {
            *p_surface = register_surface(surface, VK_ICD_WSI_PLATFORM_WIN32);
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_destroy_surface_khr(
    _instance: vk::Instance,
    surface: vk::SurfaceKHR,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        let raw = surface.as_raw();
        if raw == 0 {
            return;
        }
        let Some(platform) = owned_surfaces().lock().remove(&raw) else {
            return;
        };
        let ptr = raw as usize;
        // SAFETY: `raw` was registered by `register_surface` with matching `platform` type.
        unsafe {
            match platform {
                VK_ICD_WSI_PLATFORM_HEADLESS => {
                    drop(Box::from_raw(ptr as *mut VkIcdSurfaceHeadless));
                }
                #[cfg(target_os = "linux")]
                VK_ICD_WSI_PLATFORM_WAYLAND => {
                    drop(Box::from_raw(ptr as *mut VkIcdSurfaceWayland));
                }
                #[cfg(target_os = "linux")]
                VK_ICD_WSI_PLATFORM_XCB => {
                    drop(Box::from_raw(ptr as *mut VkIcdSurfaceXcb));
                }
                #[cfg(target_os = "linux")]
                VK_ICD_WSI_PLATFORM_XLIB => {
                    drop(Box::from_raw(ptr as *mut VkIcdSurfaceXlib));
                }
                #[cfg(target_os = "windows")]
                VK_ICD_WSI_PLATFORM_WIN32 => {
                    drop(Box::from_raw(ptr as *mut VkIcdSurfaceWin32));
                }
                _ => {}
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Surface capability & presentation queries (Class A Pure Local)
// ---------------------------------------------------------------------------

unsafe extern "system" fn vk_get_physical_device_surface_support_khr(
    physical_device: vk::PhysicalDevice,
    queue_family_index: u32,
    surface: vk::SurfaceKHR,
    p_supported: *mut vk::Bool32,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if p_supported.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: Caller passes valid `VkPhysicalDevice` and `VkSurfaceKHR`.
        let qf_count = unsafe { physical_device_queue_family_count(physical_device) };
        let valid_surface = unsafe { inspect_surface(surface).is_some() };
        let supported = valid_surface && queue_family_index < qf_count;
        // SAFETY: `p_supported` checked non-null above.
        unsafe {
            *p_supported = if supported { vk::TRUE } else { vk::FALSE };
        }
        if valid_surface {
            vk::Result::SUCCESS
        } else {
            vk::Result::ERROR_SURFACE_LOST_KHR
        }
    })
}

#[cfg(target_os = "linux")]
unsafe extern "system" fn vk_get_physical_device_wayland_presentation_support_khr(
    physical_device: vk::PhysicalDevice,
    queue_family_index: u32,
    display: *mut vk::wl_display,
) -> vk::Bool32 {
    ffi_guard(vk::FALSE, || {
        if display.is_null() {
            return vk::FALSE;
        }
        // SAFETY: Caller passes valid `VkPhysicalDevice`.
        let qf_count = unsafe { physical_device_queue_family_count(physical_device) };
        if queue_family_index < qf_count {
            vk::TRUE
        } else {
            vk::FALSE
        }
    })
}

#[cfg(target_os = "linux")]
unsafe extern "system" fn vk_get_physical_device_xcb_presentation_support_khr(
    physical_device: vk::PhysicalDevice,
    queue_family_index: u32,
    connection: *mut vk::xcb_connection_t,
    _visual_id: vk::xcb_visualid_t,
) -> vk::Bool32 {
    ffi_guard(vk::FALSE, || {
        if connection.is_null() {
            return vk::FALSE;
        }
        // SAFETY: Caller passes valid `VkPhysicalDevice`.
        let qf_count = unsafe { physical_device_queue_family_count(physical_device) };
        if queue_family_index < qf_count {
            vk::TRUE
        } else {
            vk::FALSE
        }
    })
}

#[cfg(target_os = "linux")]
unsafe extern "system" fn vk_get_physical_device_xlib_presentation_support_khr(
    physical_device: vk::PhysicalDevice,
    queue_family_index: u32,
    dpy: *mut vk::Display,
    _visual_id: vk::VisualID,
) -> vk::Bool32 {
    ffi_guard(vk::FALSE, || {
        if dpy.is_null() {
            return vk::FALSE;
        }
        // SAFETY: Caller passes valid `VkPhysicalDevice`.
        let qf_count = unsafe { physical_device_queue_family_count(physical_device) };
        if queue_family_index < qf_count {
            vk::TRUE
        } else {
            vk::FALSE
        }
    })
}

#[cfg(target_os = "windows")]
unsafe extern "system" fn vk_get_physical_device_win32_presentation_support_khr(
    physical_device: vk::PhysicalDevice,
    queue_family_index: u32,
) -> vk::Bool32 {
    ffi_guard(vk::FALSE, || {
        // SAFETY: Caller passes valid `VkPhysicalDevice`.
        let qf_count = unsafe { physical_device_queue_family_count(physical_device) };
        if queue_family_index < qf_count {
            vk::TRUE
        } else {
            vk::FALSE
        }
    })
}

fn query_surface_caps(target: SurfaceTarget) -> vk::SurfaceCapabilitiesKHR {
    let current_extent = match target {
        SurfaceTarget::Headless => vk::Extent2D {
            width: u32::MAX,
            height: u32::MAX,
        },
        #[cfg(target_os = "linux")]
        SurfaceTarget::Wayland { .. } => vk::Extent2D {
            width: u32::MAX,
            height: u32::MAX,
        },
        #[cfg(target_os = "linux")]
        SurfaceTarget::Xcb { connection, window } => {
            linux_xcb::query_window_extent(connection, window).unwrap_or(vk::Extent2D {
                width: u32::MAX,
                height: u32::MAX,
            })
        }
        #[cfg(target_os = "windows")]
        SurfaceTarget::Win32 { hwnd } => win32::query_window_extent(hwnd).unwrap_or(vk::Extent2D {
            width: u32::MAX,
            height: u32::MAX,
        }),
    };
    vk::SurfaceCapabilitiesKHR {
        min_image_count: 2,
        max_image_count: 8,
        current_extent,
        min_image_extent: vk::Extent2D {
            width: 1,
            height: 1,
        },
        max_image_extent: vk::Extent2D {
            width: 16384,
            height: 16384,
        },
        max_image_array_layers: 1,
        supported_transforms: vk::SurfaceTransformFlagsKHR::IDENTITY,
        current_transform: vk::SurfaceTransformFlagsKHR::IDENTITY,
        supported_composite_alpha: vk::CompositeAlphaFlagsKHR::OPAQUE
            | vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED
            | vk::CompositeAlphaFlagsKHR::INHERIT,
        supported_usage_flags: vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::SAMPLED,
    }
}

unsafe extern "system" fn vk_get_physical_device_surface_capabilities_khr(
    _physical_device: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
    p_surface_capabilities: *mut vk::SurfaceCapabilitiesKHR,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if p_surface_capabilities.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `surface` inspected per Khronos ABI; `p_surface_capabilities` non-null.
        let Some(target) = (unsafe { inspect_surface(surface) }) else {
            return vk::Result::ERROR_SURFACE_LOST_KHR;
        };
        unsafe {
            *p_surface_capabilities = query_surface_caps(target);
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_get_physical_device_surface_capabilities2_khr(
    _physical_device: vk::PhysicalDevice,
    p_surface_info: *const vk::PhysicalDeviceSurfaceInfo2KHR<'_>,
    p_surface_capabilities: *mut vk::SurfaceCapabilities2KHR<'_>,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if p_surface_info.is_null() || p_surface_capabilities.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: Pointers verified non-null above.
        let info = unsafe { &*p_surface_info };
        let Some(target) = (unsafe { inspect_surface(info.surface) }) else {
            return vk::Result::ERROR_SURFACE_LOST_KHR;
        };
        unsafe {
            (*p_surface_capabilities).surface_capabilities = query_surface_caps(target);
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe fn enumerate_slice<T: Copy>(
    items: &[T],
    p_count: *mut u32,
    p_out: *mut T,
) -> vk::Result {
    if p_count.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    if p_out.is_null() {
        // SAFETY: `p_count` checked non-null above.
        unsafe {
            *p_count = items.len() as u32;
        }
        return vk::Result::SUCCESS;
    }
    // SAFETY: Caller guarantees `p_out` has space for `*p_count` elements.
    let cap = unsafe { *p_count } as usize;
    let to_copy = cap.min(items.len());
    unsafe {
        ptr::copy_nonoverlapping(items.as_ptr(), p_out, to_copy);
        *p_count = to_copy as u32;
    }
    if to_copy < items.len() {
        vk::Result::INCOMPLETE
    } else {
        vk::Result::SUCCESS
    }
}

unsafe extern "system" fn vk_get_physical_device_surface_formats_khr(
    _physical_device: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
    p_surface_format_count: *mut u32,
    p_surface_formats: *mut vk::SurfaceFormatKHR,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        // SAFETY: `surface` inspected per Khronos ABI.
        if unsafe { inspect_surface(surface).is_none() } {
            return vk::Result::ERROR_SURFACE_LOST_KHR;
        }
        // SAFETY: Output pointers validated by `enumerate_slice`.
        unsafe { enumerate_slice(SUPPORTED_FORMATS, p_surface_format_count, p_surface_formats) }
    })
}

unsafe extern "system" fn vk_get_physical_device_surface_formats2_khr(
    _physical_device: vk::PhysicalDevice,
    p_surface_info: *const vk::PhysicalDeviceSurfaceInfo2KHR<'_>,
    p_surface_format_count: *mut u32,
    p_surface_formats: *mut vk::SurfaceFormat2KHR<'_>,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if p_surface_info.is_null() || p_surface_format_count.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_surface_info` checked non-null above.
        let info = unsafe { &*p_surface_info };
        if unsafe { inspect_surface(info.surface).is_none() } {
            return vk::Result::ERROR_SURFACE_LOST_KHR;
        }
        if p_surface_formats.is_null() {
            // SAFETY: `p_surface_format_count` checked non-null above.
            unsafe {
                *p_surface_format_count = SUPPORTED_FORMATS.len() as u32;
            }
            return vk::Result::SUCCESS;
        }
        // SAFETY: Caller provides space for `*p_surface_format_count` entries.
        let cap = unsafe { *p_surface_format_count } as usize;
        let to_copy = cap.min(SUPPORTED_FORMATS.len());
        for (i, &fmt) in SUPPORTED_FORMATS.iter().take(to_copy).enumerate() {
            unsafe {
                (*p_surface_formats.add(i)).surface_format = fmt;
            }
        }
        unsafe {
            *p_surface_format_count = to_copy as u32;
        }
        if to_copy < SUPPORTED_FORMATS.len() {
            vk::Result::INCOMPLETE
        } else {
            vk::Result::SUCCESS
        }
    })
}

unsafe extern "system" fn vk_get_physical_device_surface_present_modes_khr(
    _physical_device: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
    p_present_mode_count: *mut u32,
    p_present_modes: *mut vk::PresentModeKHR,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        // SAFETY: `surface` inspected per Khronos ABI.
        if unsafe { inspect_surface(surface).is_none() } {
            return vk::Result::ERROR_SURFACE_LOST_KHR;
        }
        // SAFETY: Output pointers validated by `enumerate_slice`.
        unsafe {
            enumerate_slice(
                SUPPORTED_PRESENT_MODES,
                p_present_mode_count,
                p_present_modes,
            )
        }
    })
}

// ---------------------------------------------------------------------------
// Swapchain lifecycle, ReadbackShm COHERENT_SHM backing & Presentation
// ---------------------------------------------------------------------------

struct ReadbackShmBuffer {
    buffer_handle: HeliosHandle,
    memory_handle: HeliosHandle,
    byte_len: usize,
}

struct IcdSwapchain {
    dev: Arc<IcdDeviceInner>,
    swapchain_handle: HeliosHandle,
    image_handles: Vec<HeliosHandle>,
    width: u32,
    height: u32,
    vk_format: i32,
    timeline_sync_slot: u16,
    present_id_sync_slot: u16,
    policy: PresentPolicy,
    target: SurfaceTarget,
    readback_shm: Option<ReadbackShmBuffer>,
    readback_staging: Mutex<Vec<u8>>,
    pacer: Mutex<FramePacer>,
    hybrid: Mutex<HybridPromoteState>,
    presenter: Mutex<PlatformPresenter>,
}

enum PlatformPresenter {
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
            SurfaceTarget::Wayland { display, surface } => {
                Self::Wayland(linux_wayland::WaylandPresenter::new(display, surface, use_alpha))
            }
            #[cfg(target_os = "linux")]
            SurfaceTarget::Xcb { connection, window } => {
                Self::Xcb(linux_xcb::XcbPresenter::new(connection, window, use_alpha))
            }
            #[cfg(target_os = "windows")]
            SurfaceTarget::Win32 { hwnd } => Self::Win32(win32::Win32Presenter::new(hwnd)),
        }
    }

    /// Zero-staging fast path for backends that can copy straight from a validated `COHERENT_SHM`
    /// pointer into their native compositor buffer (`wl_shm` / Win32 DIB), eliminating intermediate `Vec<u8>`.
    ///
    /// # Safety
    /// `src_ptr` must be valid for reads of `src_len` bytes for the duration of this call.
    #[cfg_attr(not(any(target_os = "linux", target_os = "windows")), allow(unused_variables))]
    unsafe fn present_from_raw_ptr(
        &mut self,
        width: u32,
        height: u32,
        src_stride: u32,
        format: i32,
        src_ptr: *const u8,
        src_len: usize,
    ) -> Option<vk::Result> {
        if width == 0 || height == 0 {
            return Some(vk::Result::SUCCESS);
        }
        match self {
            #[cfg(target_os = "linux")]
            Self::Wayland(p) => Some(unsafe {
                p.present_from_raw_ptr(width, height, src_stride, format, src_ptr, src_len)
            }),
            #[cfg(target_os = "windows")]
            Self::Win32(p) => Some(unsafe {
                p.present_from_raw_ptr(width, height, src_stride, format, src_ptr, src_len)
            }),
            _ => None,
        }
    }

    fn present(
        &mut self,
        width: u32,
        height: u32,
        src_stride: u32,
        format: i32,
        pixels: &[u8],
    ) -> vk::Result {
        if width == 0 || height == 0 {
            return vk::Result::SUCCESS;
        }
        match self {
            Self::None => vk::Result::SUCCESS,
            #[cfg(target_os = "linux")]
            Self::Wayland(p) => p.present(width, height, src_stride, format, pixels),
            #[cfg(target_os = "linux")]
            Self::Xcb(p) => p.present(width, height, src_stride, format, pixels),
            #[cfg(target_os = "windows")]
            Self::Win32(p) => p.present(width, height, src_stride, format, pixels),
        }
    }
}

fn swapchain_map() -> &'static Mutex<HashMap<u64, Arc<IcdSwapchain>>> {
    static MAP: OnceLock<Mutex<HashMap<u64, Arc<IcdSwapchain>>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

fn get_swapchain(sc: vk::SwapchainKHR) -> Option<Arc<IcdSwapchain>> {
    swapchain_map().lock().get(&sc.as_raw()).cloned()
}

fn is_rgba_format(format: i32) -> bool {
    format == vk::Format::R8G8B8A8_UNORM.as_raw()
        || format == vk::Format::R8G8B8A8_SRGB.as_raw()
        || format == vk::Format::R8G8B8A8_SNORM.as_raw()
        || format == vk::Format::R8G8B8A8_UINT.as_raw()
}

/// Copies a `width x height` 32bpp image row-by-row from `src` (`src_stride`) into `dst`
/// (`dst_stride`, typically exact tight `width * 4`), swizzling RGBA -> BGRA when `swizzle_rb` is true.
pub fn copy_rows_to_bgra(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    width: usize,
    height: usize,
    swizzle_rb: bool,
) -> bool {
    let Some(row_bytes) = width.checked_mul(4) else {
        return false;
    };
    if row_bytes == 0 || height == 0 {
        return true;
    }
    if src_stride < row_bytes || dst_stride < row_bytes {
        return false;
    }
    let Some(src_needed) = (height - 1)
        .checked_mul(src_stride)
        .and_then(|v| v.checked_add(row_bytes))
    else {
        return false;
    };
    let Some(dst_needed) = (height - 1)
        .checked_mul(dst_stride)
        .and_then(|v| v.checked_add(row_bytes))
    else {
        return false;
    };
    if src.len() < src_needed || dst.len() < dst_needed {
        return false;
    }

    if !swizzle_rb && src_stride == row_bytes && dst_stride == row_bytes {
        let total = row_bytes * height;
        dst[..total].copy_from_slice(&src[..total]);
        return true;
    }

    for y in 0..height {
        let s_row = &src[y * src_stride..y * src_stride + row_bytes];
        let d_row = &mut dst[y * dst_stride..y * dst_stride + row_bytes];
        if swizzle_rb {
            for x in (0..row_bytes).step_by(4) {
                d_row[x] = s_row[x + 2];
                d_row[x + 1] = s_row[x + 1];
                d_row[x + 2] = s_row[x];
                d_row[x + 3] = s_row[x + 3];
            }
        } else {
            d_row.copy_from_slice(s_row);
        }
    }
    true
}

/// High-bandwidth streaming copy from PCIe BAR2 Write-Combining (`resource2_wc`) SHM into
/// cached guest RAM using AVX2 `VMOVNTDQA` / SSE4.1 `MOVNTDQA` streaming loads (~10-20 GB/s vs
/// ~240 MB/s for normal loads on WC/UC PCIe BARs).
///
/// When `swizzle_rb` is true (`len` must be a multiple of 4), RGBA8 -> BGRA8 channel swap is
/// fused directly in SIMD registers (`VPSHUFB` / `PSHUFB`) in a single pass with zero extra
/// memory traffic.
///
/// # Safety
/// `src` must be valid for reads of `len` bytes, `dst` must be valid for writes of `len` bytes,
/// and the two regions must not overlap.
pub(crate) unsafe fn stream_copy_from_shm(
    src: *const u8,
    dst: *mut u8,
    len: usize,
    swizzle_rb: bool,
) {
    if len == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            if !swizzle_rb || ((src as usize) & 3) == 0 {
                // SAFETY: AVX2 runtime-checked above; caller guarantees bounds & non-overlap.
                unsafe { stream_copy_avx2(src, dst, len, swizzle_rb) };
                return;
            }
            // Rare non-4-byte-aligned source with swizzle: stream raw then swizzle in cached RAM.
            unsafe {
                stream_copy_avx2(src, dst, len, false);
                swizzle_rb_in_place(dst, len);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1")
            && std::arch::is_x86_feature_detected!("ssse3")
        {
            if !swizzle_rb || ((src as usize) & 3) == 0 {
                // SAFETY: SSE4.1+SSSE3 runtime-checked above; caller guarantees bounds & non-overlap.
                unsafe { stream_copy_sse41(src, dst, len, swizzle_rb) };
                return;
            }
            unsafe {
                stream_copy_sse41(src, dst, len, false);
                swizzle_rb_in_place(dst, len);
            }
            return;
        }
    }
    // Portable fallback: bulk copy into cached RAM then optional in-place swizzle.
    // SAFETY: Caller guarantees valid non-overlapping `src` and `dst` of `len` bytes.
    unsafe {
        ptr::copy_nonoverlapping(src, dst, len);
        if swizzle_rb {
            swizzle_rb_in_place(dst, len);
        }
    }
}

#[inline]
unsafe fn swizzle_rb_in_place(dst: *mut u8, len: usize) {
    let slice = unsafe { slice::from_raw_parts_mut(dst, len) };
    for px in slice.as_chunks_mut::<4>().0 {
        px.swap(0, 2);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn stream_copy_avx2(
    mut src: *const u8,
    mut dst: *mut u8,
    mut rem: usize,
    swizzle_rb: bool,
) {
    use core::arch::x86_64::{
        __m256i, _mm256_setr_epi8, _mm256_shuffle_epi8, _mm256_storeu_si256,
        _mm256_stream_load_si256, _mm_lfence,
    };

    _mm_lfence();
    let misalign = (src as usize) & 31;
    if misalign != 0 {
        let prefix = (32 - misalign).min(rem);
        unsafe {
            ptr::copy_nonoverlapping(src, dst, prefix);
            if swizzle_rb {
                swizzle_rb_in_place(dst, prefix);
            }
            src = src.add(prefix);
            dst = dst.add(prefix);
        }
        rem -= prefix;
    }

    if swizzle_rb {
        let mask = _mm256_setr_epi8(
            2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
            2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
        );
        while rem >= 128 {
            unsafe {
                let s = src.cast::<__m256i>();
                let d = dst.cast::<__m256i>();
                let v0 = _mm256_shuffle_epi8(_mm256_stream_load_si256(s), mask);
                let v1 = _mm256_shuffle_epi8(_mm256_stream_load_si256(s.add(1)), mask);
                let v2 = _mm256_shuffle_epi8(_mm256_stream_load_si256(s.add(2)), mask);
                let v3 = _mm256_shuffle_epi8(_mm256_stream_load_si256(s.add(3)), mask);
                _mm256_storeu_si256(d, v0);
                _mm256_storeu_si256(d.add(1), v1);
                _mm256_storeu_si256(d.add(2), v2);
                _mm256_storeu_si256(d.add(3), v3);
                src = src.add(128);
                dst = dst.add(128);
            }
            rem -= 128;
        }
        while rem >= 32 {
            unsafe {
                let v = _mm256_shuffle_epi8(_mm256_stream_load_si256(src.cast::<__m256i>()), mask);
                _mm256_storeu_si256(dst.cast::<__m256i>(), v);
                src = src.add(32);
                dst = dst.add(32);
            }
            rem -= 32;
        }
    } else {
        while rem >= 128 {
            unsafe {
                let s = src.cast::<__m256i>();
                let d = dst.cast::<__m256i>();
                let v0 = _mm256_stream_load_si256(s);
                let v1 = _mm256_stream_load_si256(s.add(1));
                let v2 = _mm256_stream_load_si256(s.add(2));
                let v3 = _mm256_stream_load_si256(s.add(3));
                _mm256_storeu_si256(d, v0);
                _mm256_storeu_si256(d.add(1), v1);
                _mm256_storeu_si256(d.add(2), v2);
                _mm256_storeu_si256(d.add(3), v3);
                src = src.add(128);
                dst = dst.add(128);
            }
            rem -= 128;
        }
        while rem >= 32 {
            unsafe {
                let v = _mm256_stream_load_si256(src.cast::<__m256i>());
                _mm256_storeu_si256(dst.cast::<__m256i>(), v);
                src = src.add(32);
                dst = dst.add(32);
            }
            rem -= 32;
        }
    }

    if rem > 0 {
        unsafe {
            ptr::copy_nonoverlapping(src, dst, rem);
            if swizzle_rb {
                swizzle_rb_in_place(dst, rem);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn stream_copy_sse41(
    mut src: *const u8,
    mut dst: *mut u8,
    mut rem: usize,
    swizzle_rb: bool,
) {
    use core::arch::x86_64::{
        __m128i, _mm_lfence, _mm_setr_epi8, _mm_shuffle_epi8, _mm_storeu_si128,
        _mm_stream_load_si128,
    };

    _mm_lfence();
    let misalign = (src as usize) & 15;
    if misalign != 0 {
        let prefix = (16 - misalign).min(rem);
        unsafe {
            ptr::copy_nonoverlapping(src, dst, prefix);
            if swizzle_rb {
                swizzle_rb_in_place(dst, prefix);
            }
            src = src.add(prefix);
            dst = dst.add(prefix);
        }
        rem -= prefix;
    }

    if swizzle_rb {
        let mask = _mm_setr_epi8(2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15);
        while rem >= 64 {
            unsafe {
                let s = src.cast::<__m128i>();
                let d = dst.cast::<__m128i>();
                let v0 = _mm_shuffle_epi8(_mm_stream_load_si128(s), mask);
                let v1 = _mm_shuffle_epi8(_mm_stream_load_si128(s.add(1)), mask);
                let v2 = _mm_shuffle_epi8(_mm_stream_load_si128(s.add(2)), mask);
                let v3 = _mm_shuffle_epi8(_mm_stream_load_si128(s.add(3)), mask);
                _mm_storeu_si128(d, v0);
                _mm_storeu_si128(d.add(1), v1);
                _mm_storeu_si128(d.add(2), v2);
                _mm_storeu_si128(d.add(3), v3);
                src = src.add(64);
                dst = dst.add(64);
            }
            rem -= 64;
        }
        while rem >= 16 {
            unsafe {
                let v = _mm_shuffle_epi8(_mm_stream_load_si128(src.cast::<__m128i>()), mask);
                _mm_storeu_si128(dst.cast::<__m128i>(), v);
                src = src.add(16);
                dst = dst.add(16);
            }
            rem -= 16;
        }
    } else {
        while rem >= 64 {
            unsafe {
                let s = src.cast::<__m128i>();
                let d = dst.cast::<__m128i>();
                let v0 = _mm_stream_load_si128(s);
                let v1 = _mm_stream_load_si128(s.add(1));
                let v2 = _mm_stream_load_si128(s.add(2));
                let v3 = _mm_stream_load_si128(s.add(3));
                _mm_storeu_si128(d, v0);
                _mm_storeu_si128(d.add(1), v1);
                _mm_storeu_si128(d.add(2), v2);
                _mm_storeu_si128(d.add(3), v3);
                src = src.add(64);
                dst = dst.add(64);
            }
            rem -= 64;
        }
        while rem >= 16 {
            unsafe {
                let v = _mm_stream_load_si128(src.cast::<__m128i>());
                _mm_storeu_si128(dst.cast::<__m128i>(), v);
                src = src.add(16);
                dst = dst.add(16);
            }
            rem -= 16;
        }
    }

    if rem > 0 {
        unsafe {
            ptr::copy_nonoverlapping(src, dst, rem);
            if swizzle_rb {
                swizzle_rb_in_place(dst, rem);
            }
        }
    }
}

/// Zero-staging variant of [`copy_rows_to_bgra`] copying directly from a raw SHM pointer into
/// a destination buffer without forming `&[u8]` over `MAP_SHARED`.
///
/// # Safety
/// `src_ptr` must be valid for reads of `src_len` bytes and not overlap `dst`.
#[cfg(any(target_os = "linux", target_os = "windows"))]
#[allow(clippy::too_many_arguments)]
unsafe fn copy_rows_to_bgra_from_ptr(
    src_ptr: *const u8,
    src_len: usize,
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    width: usize,
    height: usize,
    swizzle_rb: bool,
) -> bool {
    let Some(row_bytes) = width.checked_mul(4) else {
        return false;
    };
    if row_bytes == 0 || height == 0 {
        return true;
    }
    if src_ptr.is_null() || src_stride < row_bytes || dst_stride < row_bytes {
        return false;
    }
    let Some(src_needed) = (height - 1)
        .checked_mul(src_stride)
        .and_then(|v| v.checked_add(row_bytes))
    else {
        return false;
    };
    let Some(dst_needed) = (height - 1)
        .checked_mul(dst_stride)
        .and_then(|v| v.checked_add(row_bytes))
    else {
        return false;
    };
    if src_len < src_needed || dst.len() < dst_needed {
        return false;
    }

    if src_stride == row_bytes && dst_stride == row_bytes {
        let total = row_bytes * height;
        // Single-pass VMOVNTDQA streaming read + fused VPSHUFB swizzle (critical for PCIe BAR2 WC).
        // SAFETY: Validated non-overlapping bounds above; `total` is a multiple of 4.
        unsafe {
            stream_copy_from_shm(src_ptr, dst.as_mut_ptr(), total, swizzle_rb);
        }
        return true;
    }

    for y in 0..height {
        // SAFETY: `y * src_stride + row_bytes <= src_needed <= src_len`.
        let s_ptr = unsafe { src_ptr.add(y * src_stride) };
        let d_row = &mut dst[y * dst_stride..y * dst_stride + row_bytes];
        // SAFETY: Validated non-overlapping row bounds; `row_bytes` is a multiple of 4.
        unsafe {
            stream_copy_from_shm(s_ptr, d_row.as_mut_ptr(), row_bytes, swizzle_rb);
        }
    }
    true
}

/// Allocates a guest `COHERENT_SHM` `VkBuffer` for `ReadbackShm` (0 host `memcpy`, fits 1080p/4K).
fn try_alloc_readback_shm_buffer(
    dev: &Arc<IcdDeviceInner>,
    width: u32,
    height: u32,
) -> Option<ReadbackShmBuffer> {
    let byte_len = (width as usize).checked_mul(height as usize)?.checked_mul(4)?;
    if byte_len == 0 {
        return None;
    }
    let (buf_h, mem_h, slab_id, slab_off) = {
        let mut mem = dev.memory.lock();
        if !mem.is_coherent_shm_active() {
            return None;
        }
        let mut handles = dev.handles.lock();
        let mem_h = handles.alloc(HandleType::DeviceMemory, |q| dev.transport.consumed_cmd_seq(q))?;
        let Some((slab_id, slab_off)) =
            mem.try_alloc_shm(mem_h, byte_len as u64, |q| dev.transport.consumed_cmd_seq(q))
        else {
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
    let mut w1 = BinWriter::with_capacity(64);
    RegisterShmMemoryReq {
        memory_handle: mem_h,
        super_slab_id: slab_id,
        slab_offset: slab_off,
        size: byte_len as u64,
    }
    .encode(&mut w1);
    let _ = dev.transport.send_async_on_queue(
        0,
        OP_VK_REGISTER_SHM_MEMORY,
        0,
        dev.context_id,
        w1.as_slice(),
    );

    let mut w2 = BinWriter::with_capacity(64);
    CreateBufferReq {
        buffer_handle: buf_h,
        flags: 0,
        size: byte_len as u64,
        usage: vk::BufferUsageFlags::TRANSFER_DST.as_raw(),
        sharing_mode: vk::SharingMode::EXCLUSIVE.as_raw() as u32,
        queue_family_indices: Vec::new(),
    }
    .encode(&mut w2);
    let _ = dev
        .transport
        .send_async_on_queue(0, OP_VK_CREATE_BUFFER, 0, dev.context_id, w2.as_slice());

    let mut w3 = BinWriter::with_capacity(64);
    let bind_req = BindMemoryBatchReq {
        binds: vec![BindMemoryEntry {
            resource_handle: buf_h,
            memory_handle: mem_h,
            memory_offset: 0,
        }],
    };
    if bind_req.encode(&mut w3).is_ok() {
        let _ = dev.transport.send_async_on_queue(
            0,
            OP_VK_BIND_BUFFER_MEMORY2,
            0,
            dev.context_id,
            w3.as_slice(),
        );
    }

    Some(ReadbackShmBuffer {
        buffer_handle: buf_h,
        memory_handle: mem_h,
        byte_len,
    })
}

fn choose_initial_present_mode(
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

unsafe extern "system" fn vk_create_swapchain_khr(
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
            try_alloc_readback_shm_buffer(&dev, width, height)
        } else {
            None
        };
        let initial_mode = choose_initial_present_mode(target, policy, readback_shm.is_some());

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

unsafe extern "system" fn vk_destroy_swapchain_khr(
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

unsafe extern "system" fn vk_get_swapchain_images_khr(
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

/// Queries live XCB / Win32 window dimensions to detect resize (`SUBOPTIMAL_KHR`) or
/// minimized 0x0 windows (`ERROR_OUT_OF_DATE_KHR`).
fn check_surface_resize(target: &SurfaceTarget, sc_width: u32, sc_height: u32) -> Option<vk::Result> {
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

fn acquire_next_image_impl(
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
        let Ok((q_acq, seq_acq)) =
            dev.transport
                .send_async_on_queue(q, OP_WSI_ACQUIRE_SYNC, 0, dev.context_id, w.as_slice())
        else {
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
        let Ok((_, resp_bytes)) =
            dev.transport
                .call_sync_on_queue(q, OP_WSI_ACQUIRE_SYNC, 0, dev.context_id, w.as_slice())
        else {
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

unsafe extern "system" fn vk_acquire_next_image_khr(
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

unsafe extern "system" fn vk_acquire_next_image2_khr(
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

unsafe extern "system" fn vk_queue_present_khr(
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
        let mut wait_semaphores: Vec<HeliosHandle> =
            if info.wait_semaphore_count > 0 && !info.p_wait_semaphores.is_null() {
                // SAFETY: Caller guarantees `wait_semaphore_count` elements.
                unsafe {
                    slice::from_raw_parts(
                        info.p_wait_semaphores,
                        info.wait_semaphore_count as usize,
                    )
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
            find_pnext_const::<vk::PresentIdKHR<'_>>(
                info.p_next,
                vk::StructureType::PRESENT_ID_KHR,
            )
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
                    let t_pres = if crate::helios_profile_enabled() { Some(Instant::now()) } else { None };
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
                                let t_local = if crate::helios_profile_enabled() { Some(Instant::now()) } else { None };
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
                                                        let direct_res = raw_ptr_opt.and_then(|src_ptr| {
                                                            // SAFETY: `sc` owns `rb.memory_handle` for this call and SHM BAR2 stays mapped.
                                                            unsafe {
                                                                sc.presenter.lock().present_from_raw_ptr(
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
                                                            let mut staging = sc.readback_staging.lock();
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

unsafe extern "system" fn vk_wait_for_present_khr(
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

unsafe extern "system" fn vk_get_refresh_cycle_duration_google(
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

unsafe extern "system" fn vk_get_past_presentation_timing_google(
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

// ---------------------------------------------------------------------------
// Linux dynamic loader helper (zero hard GUI link dependencies)
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
mod linux_dl {
    use std::ffi::{c_char, c_int, c_void};

    pub const RTLD_LAZY: c_int = 0x00001;
    pub const RTLD_LOCAL: c_int = 0x00000;

    unsafe extern "C" {
        pub fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        pub fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    /// # Safety
    /// `handle` must be a valid `dlopen` handle and `name` NUL-terminated; `T` must match the C symbol ABI.
    pub unsafe fn sym<T: Copy>(handle: *mut c_void, name: &[u8]) -> Option<T> {
        // SAFETY: Caller guarantees valid `handle` and NUL-terminated `name`.
        let p = unsafe { dlsym(handle, name.as_ptr().cast::<c_char>()) };
        if p.is_null() {
            None
        } else {
            // SAFETY: Non-null symbol pointer cast to matching `extern "C" fn` type `T`.
            Some(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) })
        }
    }
}

// ---------------------------------------------------------------------------
// Linux Wayland `wl_shm` presenter (double-buffered, dynamic libwayland-client)
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
mod linux_wayland {
    use super::linux_dl;
    use super::{copy_rows_to_bgra, copy_rows_to_bgra_from_ptr, is_rgba_format};
    use ash::vk;
    use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
    use std::ptr;
    use std::slice;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::OnceLock;

    const WL_DISPLAY_GET_REGISTRY: u32 = 1;
    const WL_REGISTRY_BIND: u32 = 0;
    const WL_SHM_CREATE_POOL: u32 = 0;
    const WL_SHM_POOL_CREATE_BUFFER: u32 = 0;
    const WL_SHM_POOL_DESTROY: u32 = 1;
    const WL_BUFFER_DESTROY: u32 = 0;
    const WL_SURFACE_ATTACH: u32 = 1;
    const WL_SURFACE_DAMAGE: u32 = 2;
    const WL_SURFACE_COMMIT: u32 = 6;
    const WL_SHM_FORMAT_ARGB8888: u32 = 0;
    const WL_SHM_FORMAT_XRGB8888: u32 = 1;

    #[repr(C)]
    #[derive(Clone, Copy)]
    union WlArgument {
        i: i32,
        u: u32,
        s: *const c_char,
        o: *mut c_void,
        n: u32,
        h: i32,
    }

    #[repr(C)]
    struct WlRegistryListener {
        global: unsafe extern "C" fn(
            data: *mut c_void,
            registry: *mut c_void,
            name: u32,
            interface: *const c_char,
            version: u32,
        ),
        global_remove: unsafe extern "C" fn(data: *mut c_void, registry: *mut c_void, name: u32),
    }

    #[repr(C)]
    struct WlBufferListener {
        release: unsafe extern "C" fn(data: *mut c_void, wl_buffer: *mut c_void),
    }

    static WL_BUFFER_LISTENER: WlBufferListener = WlBufferListener {
        release: on_buffer_release,
    };

    unsafe extern "C" fn on_buffer_release(data: *mut c_void, _wl_buffer: *mut c_void) {
        if !data.is_null() {
            // SAFETY: `data` points to a heap-pinned `AtomicBool` owned by `ShmSlot`
            // whose lifetime outlives the Wayland `wl_buffer` proxy (M4 fix).
            let busy = unsafe { &*(data.cast::<AtomicBool>()) };
            busy.store(false, Ordering::Release);
        }
    }

    struct WaylandApi {
        _lib: usize,
        display_create_queue: unsafe extern "C" fn(*mut c_void) -> *mut c_void,
        display_dispatch_queue_pending: unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,
        display_roundtrip_queue: unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,
        display_flush: unsafe extern "C" fn(*mut c_void) -> c_int,
        display_get_error: unsafe extern "C" fn(*mut c_void) -> c_int,
        event_queue_destroy: unsafe extern "C" fn(*mut c_void),
        proxy_create_wrapper: unsafe extern "C" fn(*mut c_void) -> *mut c_void,
        proxy_wrapper_destroy: unsafe extern "C" fn(*mut c_void),
        proxy_set_queue: unsafe extern "C" fn(*mut c_void, *mut c_void),
        proxy_add_listener: unsafe extern "C" fn(*mut c_void, *const c_void, *mut c_void) -> c_int,
        proxy_marshal_array: unsafe extern "C" fn(*mut c_void, u32, *mut WlArgument),
        proxy_marshal_array_constructor:
            unsafe extern "C" fn(*mut c_void, u32, *mut WlArgument, *const c_void) -> *mut c_void,
        proxy_marshal_array_constructor_versioned: unsafe extern "C" fn(
            *mut c_void,
            u32,
            *mut WlArgument,
            *const c_void,
            u32,
        ) -> *mut c_void,
        proxy_destroy: unsafe extern "C" fn(*mut c_void),
        registry_interface: usize,
        shm_interface: usize,
        shm_pool_interface: usize,
        buffer_interface: usize,
    }

    // SAFETY: Function pointers and immutable `wl_interface` symbols loaded from libwayland-client.
    unsafe impl Send for WaylandApi {}
    // SAFETY: Immutable symbol table shared across threads.
    unsafe impl Sync for WaylandApi {}

    fn api() -> Option<&'static WaylandApi> {
        static API: OnceLock<Option<WaylandApi>> = OnceLock::new();
        API.get_or_init(|| {
            // SAFETY: Dynamic loading of standard `libwayland-client.so.0` symbols.
            unsafe {
                let lib = linux_dl::dlopen(
                    c"libwayland-client.so.0".as_ptr(),
                    linux_dl::RTLD_LAZY | linux_dl::RTLD_LOCAL,
                );
                if lib.is_null() {
                    return None;
                }
                let reg_if =
                    linux_dl::dlsym(lib, c"wl_registry_interface".as_ptr()) as usize;
                let shm_if = linux_dl::dlsym(lib, c"wl_shm_interface".as_ptr()) as usize;
                let pool_if =
                    linux_dl::dlsym(lib, c"wl_shm_pool_interface".as_ptr()) as usize;
                let buf_if = linux_dl::dlsym(lib, c"wl_buffer_interface".as_ptr()) as usize;
                if reg_if == 0 || shm_if == 0 || pool_if == 0 || buf_if == 0 {
                    return None;
                }
                Some(WaylandApi {
                    _lib: lib as usize,
                    display_create_queue: linux_dl::sym(lib, b"wl_display_create_queue\0")?,
                    display_dispatch_queue_pending: linux_dl::sym(
                        lib,
                        b"wl_display_dispatch_queue_pending\0",
                    )?,
                    display_roundtrip_queue: linux_dl::sym(lib, b"wl_display_roundtrip_queue\0")?,
                    display_flush: linux_dl::sym(lib, b"wl_display_flush\0")?,
                    display_get_error: linux_dl::sym(lib, b"wl_display_get_error\0")?,
                    event_queue_destroy: linux_dl::sym(lib, b"wl_event_queue_destroy\0")?,
                    proxy_create_wrapper: linux_dl::sym(lib, b"wl_proxy_create_wrapper\0")?,
                    proxy_wrapper_destroy: linux_dl::sym(lib, b"wl_proxy_wrapper_destroy\0")?,
                    proxy_set_queue: linux_dl::sym(lib, b"wl_proxy_set_queue\0")?,
                    proxy_add_listener: linux_dl::sym(lib, b"wl_proxy_add_listener\0")?,
                    proxy_marshal_array: linux_dl::sym(lib, b"wl_proxy_marshal_array\0")?,
                    proxy_marshal_array_constructor: linux_dl::sym(
                        lib,
                        b"wl_proxy_marshal_array_constructor\0",
                    )?,
                    proxy_marshal_array_constructor_versioned: linux_dl::sym(
                        lib,
                        b"wl_proxy_marshal_array_constructor_versioned\0",
                    )?,
                    proxy_destroy: linux_dl::sym(lib, b"wl_proxy_destroy\0")?,
                    registry_interface: reg_if,
                    shm_interface: shm_if,
                    shm_pool_interface: pool_if,
                    buffer_interface: buf_if,
                })
            }
        })
        .as_ref()
    }

    struct RegistryProbe {
        api: &'static WaylandApi,
        shm_proxy: *mut c_void,
    }

    unsafe extern "C" fn on_registry_global(
        data: *mut c_void,
        registry: *mut c_void,
        name: u32,
        interface: *const c_char,
        version: u32,
    ) {
        if data.is_null() || interface.is_null() {
            return;
        }
        // SAFETY: `data` points to live `RegistryProbe` on stack during roundtrip.
        let probe = unsafe { &mut *(data.cast::<RegistryProbe>()) };
        if !probe.shm_proxy.is_null() {
            return;
        }
        // SAFETY: Wayland passes valid NUL-terminated interface name.
        let Ok(iface) = unsafe { CStr::from_ptr(interface) }.to_str() else {
            return;
        };
        if iface == "wl_shm" {
            let bind_ver = version.min(1);
            let mut args = [
                WlArgument { u: name },
                WlArgument { s: interface },
                WlArgument { u: bind_ver },
                WlArgument { o: ptr::null_mut() },
            ];
            // SAFETY: Standard Wayland registry bind call.
            probe.shm_proxy = unsafe {
                (probe.api.proxy_marshal_array_constructor_versioned)(
                    registry,
                    WL_REGISTRY_BIND,
                    args.as_mut_ptr(),
                    probe.api.shm_interface as *const c_void,
                    bind_ver,
                )
            };
        }
    }

    unsafe extern "C" fn on_registry_global_remove(
        _data: *mut c_void,
        _registry: *mut c_void,
        _name: u32,
    ) {
    }

    struct ShmSlot {
        fd: c_int,
        ptr: *mut u8,
        len: usize,
        width: u32,
        height: u32,
        wl_buffer: *mut c_void,
        /// Heap-pinned compositor-in-use flag cleared by `wl_buffer.release` (M4 fix).
        busy: Box<AtomicBool>,
    }

    // SAFETY: `ShmSlot` is only accessed under `IcdSwapchain::presenter` mutex.
    unsafe impl Send for ShmSlot {}

    impl ShmSlot {
        fn destroy(&mut self, wl: &WaylandApi) {
            // SAFETY: Valid handles created by `ShmSlot::create`.
            // Destroying `wl_buffer` BEFORE `self.busy` drops guarantees `on_buffer_release`
            // can never dereference freed memory.
            unsafe {
                if !self.wl_buffer.is_null() {
                    let mut args: [WlArgument; 0] = [];
                    (wl.proxy_marshal_array)(self.wl_buffer, WL_BUFFER_DESTROY, args.as_mut_ptr());
                    (wl.proxy_destroy)(self.wl_buffer);
                    self.wl_buffer = ptr::null_mut();
                }
                if !self.ptr.is_null() && self.len > 0 {
                    libc::munmap(self.ptr.cast::<c_void>(), self.len);
                    self.ptr = ptr::null_mut();
                }
                if self.fd >= 0 {
                    libc::close(self.fd);
                    self.fd = -1;
                }
            }
        }
    }

    pub struct WaylandPresenter {
        display: usize,
        surface: usize,
        use_alpha: bool,
        queue: usize,
        shm: usize,
        slots: Vec<Option<ShmSlot>>,
        next_slot: usize,
    }

    impl WaylandPresenter {
        pub fn new(display: usize, surface: usize, use_alpha: bool) -> Self {
            Self {
                display,
                surface,
                use_alpha,
                queue: 0,
                shm: 0,
                slots: vec![None, None, None],
                next_slot: 0,
            }
        }

        fn ensure_shm(&mut self, wl: &'static WaylandApi) -> bool {
            if self.shm != 0 {
                return true;
            }
            let dpy = self.display as *mut c_void;
            if dpy.is_null() {
                return false;
            }
            // SAFETY: Standard Wayland private event queue + registry roundtrip.
            unsafe {
                if (wl.display_get_error)(dpy) != 0 {
                    return false;
                }
                let queue = (wl.display_create_queue)(dpy);
                if queue.is_null() {
                    return false;
                }
                let wrapper = (wl.proxy_create_wrapper)(dpy);
                if wrapper.is_null() {
                    (wl.event_queue_destroy)(queue);
                    return false;
                }
                (wl.proxy_set_queue)(wrapper, queue);
                let mut reg_args = [WlArgument { o: ptr::null_mut() }];
                let registry = (wl.proxy_marshal_array_constructor)(
                    wrapper,
                    WL_DISPLAY_GET_REGISTRY,
                    reg_args.as_mut_ptr(),
                    wl.registry_interface as *const c_void,
                );
                if registry.is_null() {
                    (wl.proxy_wrapper_destroy)(wrapper);
                    (wl.event_queue_destroy)(queue);
                    return false;
                }
                let mut probe = RegistryProbe {
                    api: wl,
                    shm_proxy: ptr::null_mut(),
                };
                let listener = WlRegistryListener {
                    global: on_registry_global,
                    global_remove: on_registry_global_remove,
                };
                (wl.proxy_add_listener)(
                    registry,
                    (&listener as *const WlRegistryListener).cast::<c_void>(),
                    (&mut probe as *mut RegistryProbe).cast::<c_void>(),
                );
                let rc = (wl.display_roundtrip_queue)(dpy, queue);
                (wl.proxy_destroy)(registry);
                (wl.proxy_wrapper_destroy)(wrapper);
                if rc < 0 || probe.shm_proxy.is_null() {
                    (wl.event_queue_destroy)(queue);
                    return false;
                }
                self.queue = queue as usize;
                self.shm = probe.shm_proxy as usize;
                true
            }
        }

        /// Zero-staging present copying directly from a validated raw SHM pointer into `wl_shm`.
        ///
        /// # Safety
        /// `src_ptr` must be valid for reads of `src_len` bytes for the duration of this call.
        pub unsafe fn present_from_raw_ptr(
            &mut self,
            width: u32,
            height: u32,
            src_stride: u32,
            format: i32,
            src_ptr: *const u8,
            src_len: usize,
        ) -> vk::Result {
            self.present_with(width, height, |dst, tight_stride| unsafe {
                copy_rows_to_bgra_from_ptr(
                    src_ptr,
                    src_len,
                    src_stride as usize,
                    dst,
                    tight_stride,
                    width as usize,
                    height as usize,
                    is_rgba_format(format),
                )
            })
        }

        pub fn present(
            &mut self,
            width: u32,
            height: u32,
            src_stride: u32,
            format: i32,
            pixels: &[u8],
        ) -> vk::Result {
            self.present_with(width, height, |dst, tight_stride| {
                copy_rows_to_bgra(
                    pixels,
                    src_stride as usize,
                    dst,
                    tight_stride,
                    width as usize,
                    height as usize,
                    is_rgba_format(format),
                )
            })
        }

        fn present_with(
            &mut self,
            width: u32,
            height: u32,
            fill_dst: impl FnOnce(&mut [u8], usize) -> bool,
        ) -> vk::Result {
            let Some(wl) = api() else {
                return vk::Result::ERROR_SURFACE_LOST_KHR;
            };
            if !self.ensure_shm(wl) {
                return vk::Result::ERROR_SURFACE_LOST_KHR;
            }
            let Some(tight_stride) = (width as usize).checked_mul(4) else {
                return vk::Result::ERROR_SURFACE_LOST_KHR;
            };
            let Some(byte_len) = tight_stride.checked_mul(height as usize) else {
                return vk::Result::ERROR_SURFACE_LOST_KHR;
            };
            if byte_len == 0 || byte_len > i32::MAX as usize {
                return vk::Result::ERROR_OUT_OF_HOST_MEMORY;
            }
            let dpy = self.display as *mut c_void;
            let queue = self.queue as *mut c_void;
            // Pump pending `wl_buffer.release` events on our private queue (M4 fix).
            // SAFETY: `dpy` and `queue` validated in `ensure_shm`.
            unsafe {
                let _ = (wl.display_dispatch_queue_pending)(dpy, queue);
            }

            // Pick a non-busy slot; NEVER overwrite a busy `wl_buffer`! If all current slots are
            // held by the compositor, pump/roundtrip, grow up to 8 slots, or wait for release.
            const MAX_WL_SLOTS: usize = 8;
            let find_free_slot = |slots: &[Option<ShmSlot>], start: usize| -> Option<usize> {
                if slots.is_empty() {
                    return None;
                }
                for step in 0..slots.len() {
                    let i = (start + step) % slots.len();
                    match &slots[i] {
                        None => return Some(i),
                        Some(s) if !s.busy.load(Ordering::Acquire) => return Some(i),
                        Some(_) => {}
                    }
                }
                None
            };
            let slot_idx = match find_free_slot(&self.slots, self.next_slot) {
                Some(i) => i,
                None => {
                    // SAFETY: Private Wayland event queue roundtrip collects pending release events.
                    unsafe {
                        let _ = (wl.display_roundtrip_queue)(dpy, queue);
                    }
                    if let Some(i) = find_free_slot(&self.slots, self.next_slot) {
                        i
                    } else if self.slots.len() < MAX_WL_SLOTS {
                        self.slots.push(None);
                        self.slots.len() - 1
                    } else {
                        // All 8 slots are held by the compositor: wait up to 50 roundtrips for release.
                        let mut released = None;
                        for _ in 0..50 {
                            unsafe {
                                if (wl.display_roundtrip_queue)(dpy, queue) < 0 {
                                    return vk::Result::ERROR_SURFACE_LOST_KHR;
                                }
                            }
                            if let Some(i) = find_free_slot(&self.slots, self.next_slot) {
                                released = Some(i);
                                break;
                            }
                            std::thread::sleep(std::time::Duration::from_millis(1));
                        }
                        let Some(i) = released else {
                            return vk::Result::ERROR_OUT_OF_DATE_KHR;
                        };
                        i
                    }
                }
            };
            self.next_slot = (slot_idx + 1) % self.slots.len();

            let need_recreate = match &self.slots[slot_idx] {
                Some(s) => s.width != width || s.height != height || s.len < byte_len,
                None => true,
            };
            if need_recreate {
                if let Some(mut old) = self.slots[slot_idx].take() {
                    if old.busy.load(Ordering::Acquire) {
                        // SAFETY: Wait for compositor release before destroying an active buffer.
                        unsafe {
                            let _ = (wl.display_roundtrip_queue)(dpy, queue);
                        }
                    }
                    old.destroy(wl);
                }
                // SAFETY: `memfd_create` + `ftruncate` + `mmap` + `wl_shm::create_pool`.
                let created = unsafe {
                    let fd = libc::memfd_create(
                        c"helios-wl-shm".as_ptr(),
                        libc::MFD_CLOEXEC as c_uint,
                    );
                    if fd < 0 {
                        return vk::Result::ERROR_OUT_OF_HOST_MEMORY;
                    }
                    if libc::ftruncate(fd, byte_len as libc::off_t) != 0 {
                        libc::close(fd);
                        return vk::Result::ERROR_OUT_OF_HOST_MEMORY;
                    }
                    let ptr = libc::mmap(
                        ptr::null_mut(),
                        byte_len,
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_SHARED,
                        fd,
                        0,
                    );
                    if ptr == libc::MAP_FAILED || ptr.is_null() {
                        libc::close(fd);
                        return vk::Result::ERROR_OUT_OF_HOST_MEMORY;
                    }
                    let mut pool_args = [
                        WlArgument { o: ptr::null_mut() },
                        WlArgument { h: fd },
                        WlArgument { i: byte_len as i32 },
                    ];
                    let pool = (wl.proxy_marshal_array_constructor)(
                        self.shm as *mut c_void,
                        WL_SHM_CREATE_POOL,
                        pool_args.as_mut_ptr(),
                        wl.shm_pool_interface as *const c_void,
                    );
                    if pool.is_null() {
                        libc::munmap(ptr, byte_len);
                        libc::close(fd);
                        return vk::Result::ERROR_SURFACE_LOST_KHR;
                    }
                    let mut buf_args = [
                        WlArgument { o: ptr::null_mut() },
                        WlArgument { i: 0 },
                        WlArgument { i: width as i32 },
                        WlArgument { i: height as i32 },
                        WlArgument {
                            i: tight_stride as i32,
                        },
                        WlArgument {
                            u: if self.use_alpha {
                                WL_SHM_FORMAT_ARGB8888
                            } else {
                                WL_SHM_FORMAT_XRGB8888
                            },
                        },
                    ];
                    let wl_buf = (wl.proxy_marshal_array_constructor)(
                        pool,
                        WL_SHM_POOL_CREATE_BUFFER,
                        buf_args.as_mut_ptr(),
                        wl.buffer_interface as *const c_void,
                    );
                    let mut destroy_args: [WlArgument; 0] = [];
                    (wl.proxy_marshal_array)(pool, WL_SHM_POOL_DESTROY, destroy_args.as_mut_ptr());
                    (wl.proxy_destroy)(pool);
                    if wl_buf.is_null() {
                        libc::munmap(ptr, byte_len);
                        libc::close(fd);
                        return vk::Result::ERROR_SURFACE_LOST_KHR;
                    }
                    let busy = Box::new(AtomicBool::new(false));
                    let busy_ptr = (&*busy as *const AtomicBool) as *mut c_void;
                    (wl.proxy_set_queue)(wl_buf, queue);
                    (wl.proxy_add_listener)(
                        wl_buf,
                        (&WL_BUFFER_LISTENER as *const WlBufferListener).cast::<c_void>(),
                        busy_ptr,
                    );
                    ShmSlot {
                        fd,
                        ptr: ptr.cast::<u8>(),
                        len: byte_len,
                        width,
                        height,
                        wl_buffer: wl_buf,
                        busy,
                    }
                };
                self.slots[slot_idx] = Some(created);
            }

            let Some(slot) = self.slots[slot_idx].as_mut() else {
                return vk::Result::ERROR_SURFACE_LOST_KHR;
            };
            // SAFETY: `slot.ptr` is mapped for `slot.len >= byte_len` bytes and not busy.
            let dst = unsafe { slice::from_raw_parts_mut(slot.ptr, byte_len) };
            if !fill_dst(dst, tight_stride) {
                return vk::Result::ERROR_SURFACE_LOST_KHR;
            }

            let surface = self.surface as *mut c_void;
            // Mark busy BEFORE commit so the compositor's `wl_buffer.release` clears it (M4 fix).
            slot.busy.store(true, Ordering::Release);
            // SAFETY: Attaching valid `wl_buffer` to `wl_surface` and committing.
            unsafe {
                let mut attach_args = [
                    WlArgument { o: slot.wl_buffer },
                    WlArgument { i: 0 },
                    WlArgument { i: 0 },
                ];
                (wl.proxy_marshal_array)(surface, WL_SURFACE_ATTACH, attach_args.as_mut_ptr());
                let mut dmg_args = [
                    WlArgument { i: 0 },
                    WlArgument { i: 0 },
                    WlArgument { i: width as i32 },
                    WlArgument { i: height as i32 },
                ];
                (wl.proxy_marshal_array)(surface, WL_SURFACE_DAMAGE, dmg_args.as_mut_ptr());
                let mut commit_args: [WlArgument; 0] = [];
                (wl.proxy_marshal_array)(surface, WL_SURFACE_COMMIT, commit_args.as_mut_ptr());
                if (wl.display_flush)(dpy) < 0 {
                    slot.busy.store(false, Ordering::Release);
                    return vk::Result::ERROR_SURFACE_LOST_KHR;
                }
            }
            vk::Result::SUCCESS
        }
    }

    impl Drop for WaylandPresenter {
        fn drop(&mut self) {
            if let Some(wl) = api() {
                for slot in &mut self.slots {
                    if let Some(mut s) = slot.take() {
                        s.destroy(wl);
                    }
                }
                // SAFETY: Valid Wayland proxies owned by this presenter.
                unsafe {
                    if self.shm != 0 {
                        (wl.proxy_destroy)(self.shm as *mut c_void);
                        self.shm = 0;
                    }
                    if self.queue != 0 {
                        (wl.event_queue_destroy)(self.queue as *mut c_void);
                        self.queue = 0;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Linux XCB / Xlib presenter (dynamic libxcb.so.1 + optional libX11-xcb.so.1)
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
mod linux_xcb {
    use super::linux_dl;
    use super::{copy_rows_to_bgra, is_rgba_format};
    use ash::vk;
    use std::ffi::{c_int, c_void};
    use std::ptr;
    use std::sync::OnceLock;

    const XCB_IMAGE_FORMAT_Z_PIXMAP: u8 = 2;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct XcbVoidCookie {
        sequence: u32,
    }

    #[repr(C)]
    struct XcbGetGeometryReply {
        response_type: u8,
        depth: u8,
        sequence: u16,
        length: u32,
        root: u32,
        x: i16,
        y: i16,
        width: u16,
        height: u16,
        border_width: u16,
        pad0: [u8; 2],
    }

    struct XcbApi {
        _lib: usize,
        connection_has_error: unsafe extern "C" fn(*mut c_void) -> c_int,
        generate_id: unsafe extern "C" fn(*mut c_void) -> u32,
        create_gc:
            unsafe extern "C" fn(*mut c_void, u32, u32, u32, *const c_void) -> XcbVoidCookie,
        free_gc: unsafe extern "C" fn(*mut c_void, u32) -> XcbVoidCookie,
        get_geometry: unsafe extern "C" fn(*mut c_void, u32) -> XcbVoidCookie,
        get_geometry_reply: unsafe extern "C" fn(
            *mut c_void,
            XcbVoidCookie,
            *mut *mut c_void,
        ) -> *mut XcbGetGeometryReply,
        put_image: unsafe extern "C" fn(
            *mut c_void,
            u8,
            u32,
            u32,
            u16,
            u16,
            i16,
            i16,
            u8,
            u8,
            u32,
            *const u8,
        ) -> XcbVoidCookie,
        flush: unsafe extern "C" fn(*mut c_void) -> c_int,
        get_maximum_request_length: Option<unsafe extern "C" fn(*mut c_void) -> u32>,
    }

    // SAFETY: Immutable function pointer table loaded from `libxcb.so.1`.
    unsafe impl Send for XcbApi {}
    // SAFETY: Immutable function pointer table.
    unsafe impl Sync for XcbApi {}

    fn api() -> Option<&'static XcbApi> {
        static API: OnceLock<Option<XcbApi>> = OnceLock::new();
        API.get_or_init(|| {
            // SAFETY: Dynamic loading of standard `libxcb.so.1` symbols.
            unsafe {
                let lib = linux_dl::dlopen(
                    c"libxcb.so.1".as_ptr(),
                    linux_dl::RTLD_LAZY | linux_dl::RTLD_LOCAL,
                );
                if lib.is_null() {
                    return None;
                }
                Some(XcbApi {
                    _lib: lib as usize,
                    connection_has_error: linux_dl::sym(lib, b"xcb_connection_has_error\0")?,
                    generate_id: linux_dl::sym(lib, b"xcb_generate_id\0")?,
                    create_gc: linux_dl::sym(lib, b"xcb_create_gc\0")?,
                    free_gc: linux_dl::sym(lib, b"xcb_free_gc\0")?,
                    get_geometry: linux_dl::sym(lib, b"xcb_get_geometry\0")?,
                    get_geometry_reply: linux_dl::sym(lib, b"xcb_get_geometry_reply\0")?,
                    put_image: linux_dl::sym(lib, b"xcb_put_image\0")?,
                    flush: linux_dl::sym(lib, b"xcb_flush\0")?,
                    get_maximum_request_length: linux_dl::sym(
                        lib,
                        b"xcb_get_maximum_request_length\0",
                    ),
                })
            }
        })
        .as_ref()
    }

    pub fn xlib_to_xcb_connection(dpy: *mut c_void) -> Option<*mut c_void> {
        type XGetXcbFn = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
        static FN: OnceLock<Option<XGetXcbFn>> = OnceLock::new();
        let f = (*FN.get_or_init(|| {
            // SAFETY: Dynamic lookup of `XGetXCBConnection` from `libX11-xcb.so.1`.
            unsafe {
                let lib = linux_dl::dlopen(
                    c"libX11-xcb.so.1".as_ptr(),
                    linux_dl::RTLD_LAZY | linux_dl::RTLD_LOCAL,
                );
                if lib.is_null() {
                    return None;
                }
                linux_dl::sym::<XGetXcbFn>(lib, b"XGetXCBConnection\0")
            }
        }))?;
        // SAFETY: Caller supplies valid Xlib `Display*`.
        let conn = unsafe { f(dpy) };
        if conn.is_null() {
            None
        } else {
            Some(conn)
        }
    }

    pub fn query_window_extent(connection: usize, window: u32) -> Option<vk::Extent2D> {
        let xcb = api()?;
        let conn = connection as *mut c_void;
        if conn.is_null() || window == 0 {
            return None;
        }
        // SAFETY: Valid XCB connection and window; reply freed with `libc::free`.
        unsafe {
            if (xcb.connection_has_error)(conn) != 0 {
                return None;
            }
            let cookie = (xcb.get_geometry)(conn, window);
            let reply = (xcb.get_geometry_reply)(conn, cookie, ptr::null_mut());
            if reply.is_null() {
                return None;
            }
            let ext = vk::Extent2D {
                width: (*reply).width as u32,
                height: (*reply).height as u32,
            };
            libc::free(reply.cast::<c_void>());
            Some(ext)
        }
    }

    pub struct XcbPresenter {
        connection: usize,
        window: u32,
        gc: u32,
        depth: u8,
        use_alpha: bool,
        max_req_bytes: usize,
        staging: Vec<u8>,
    }

    impl XcbPresenter {
        pub fn new(connection: usize, window: u32, use_alpha: bool) -> Self {
            Self {
                connection,
                window,
                gc: 0,
                depth: 24,
                use_alpha,
                max_req_bytes: 256 * 1024,
                staging: Vec::new(),
            }
        }

        fn ensure_gc(&mut self, xcb: &XcbApi) -> bool {
            let conn = self.connection as *mut c_void;
            if conn.is_null() || self.window == 0 {
                return false;
            }
            // SAFETY: Valid XCB connection and window.
            unsafe {
                if (xcb.connection_has_error)(conn) != 0 {
                    return false;
                }
                if self.gc == 0 {
                    let cookie = (xcb.get_geometry)(conn, self.window);
                    let reply = (xcb.get_geometry_reply)(conn, cookie, ptr::null_mut());
                    if !reply.is_null() {
                        if (*reply).depth == 24 || (*reply).depth == 32 {
                            self.depth = (*reply).depth;
                        }
                        libc::free(reply.cast::<c_void>());
                    }
                    if let Some(get_max_req) = xcb.get_maximum_request_length {
                        let units = get_max_req(conn) as usize;
                        // X11 request length is in 4-byte units; reserve 256B for PutImage header.
                        let max_bytes = units.saturating_mul(4).saturating_sub(256);
                        if max_bytes >= 4096 {
                            self.max_req_bytes = max_bytes.min(1024 * 1024);
                        }
                    }
                    let gc = (xcb.generate_id)(conn);
                    (xcb.create_gc)(conn, gc, self.window, 0, ptr::null());
                    self.gc = gc;
                }
            }
            true
        }

        pub fn present(
            &mut self,
            width: u32,
            height: u32,
            src_stride: u32,
            format: i32,
            pixels: &[u8],
        ) -> vk::Result {
            let Some(xcb) = api() else {
                return vk::Result::ERROR_SURFACE_LOST_KHR;
            };
            if !self.ensure_gc(xcb) {
                return vk::Result::ERROR_SURFACE_LOST_KHR;
            }
            // `xcb_put_image` takes `dst_y: i16`, so clamp dimensions to `i16::MAX` to prevent overflow.
            if width > i16::MAX as u32 || height > i16::MAX as u32 {
                return vk::Result::ERROR_OUT_OF_DATE_KHR;
            }
            let w = width as usize;
            let h = height as usize;
            let Some(tight_stride) = w.checked_mul(4) else {
                return vk::Result::ERROR_SURFACE_LOST_KHR;
            };
            let Some(needed) = tight_stride.checked_mul(h) else {
                return vk::Result::ERROR_SURFACE_LOST_KHR;
            };
            let swizzle = is_rgba_format(format);
            let force_opaque = self.depth == 32 && !self.use_alpha;
            let data: &[u8] = if !swizzle && !force_opaque && src_stride as usize == tight_stride {
                if pixels.len() < needed {
                    return vk::Result::ERROR_SURFACE_LOST_KHR;
                }
                &pixels[..needed]
            } else {
                if self.staging.len() != needed {
                    self.staging.resize(needed, 0);
                }
                if !copy_rows_to_bgra(
                    pixels,
                    src_stride as usize,
                    &mut self.staging,
                    tight_stride,
                    w,
                    h,
                    swizzle,
                ) {
                    return vk::Result::ERROR_SURFACE_LOST_KHR;
                }
                if force_opaque {
                    for px in self.staging.as_chunks_mut::<4>().0 {
                        px[3] = 0xFF;
                    }
                }
                &self.staging
            };

            // Strip-chunked `xcb_put_image` strictly honors `xcb_get_maximum_request_length`.
            let rows_per_strip = (self.max_req_bytes / tight_stride).max(1);
            let conn = self.connection as *mut c_void;
            let mut y = 0usize;
            // SAFETY: `offset + len <= data.len()` and `y <= i16::MAX` verified by bounds above.
            unsafe {
                while y < h {
                    let strip_h = rows_per_strip.min(h - y);
                    let offset = y * tight_stride;
                    let len = strip_h * tight_stride;
                    (xcb.put_image)(
                        conn,
                        XCB_IMAGE_FORMAT_Z_PIXMAP,
                        self.window,
                        self.gc,
                        width as u16,
                        strip_h as u16,
                        0,
                        y as i16,
                        0,
                        self.depth,
                        len as u32,
                        data.as_ptr().add(offset),
                    );
                    y += strip_h;
                }
                if (xcb.flush)(conn) <= 0 {
                    return vk::Result::ERROR_SURFACE_LOST_KHR;
                }
            }
            vk::Result::SUCCESS
        }
    }

    impl Drop for XcbPresenter {
        fn drop(&mut self) {
            if self.gc != 0 && self.connection != 0 {
                if let Some(xcb) = api() {
                    let conn = self.connection as *mut c_void;
                    // SAFETY: Freeing GC owned by this presenter on a valid XCB connection.
                    unsafe {
                        if (xcb.connection_has_error)(conn) == 0 {
                            (xcb.free_gc)(conn, self.gc);
                            (xcb.flush)(conn);
                        }
                    }
                }
                self.gc = 0;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Windows Win32 presenter (persistent CreateDIBSection + BitBlt, StretchDIBits fallback)
// ---------------------------------------------------------------------------

#[cfg(target_os = "windows")]
mod win32 {
    use super::{copy_rows_to_bgra, copy_rows_to_bgra_from_ptr, is_rgba_format};
    use ash::vk;
    use std::ffi::c_void;
    use std::ptr;

    const BI_RGB: u32 = 0;
    const DIB_RGB_COLORS: u32 = 0;
    const SRCCOPY: u32 = 0x00CC_0020;
    const MONITOR_DEFAULTTONEAREST: u32 = 2;
    const GA_ROOT: u32 = 2;

    #[repr(C)]
    struct Rect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    #[repr(C)]
    struct MonitorInfo {
        cb_size: u32,
        rc_monitor: Rect,
        rc_work: Rect,
        dw_flags: u32,
    }

    #[repr(C)]
    struct BitmapInfoHeader {
        bi_size: u32,
        bi_width: i32,
        bi_height: i32,
        bi_planes: u16,
        bi_bit_count: u16,
        bi_compression: u32,
        bi_size_image: u32,
        bi_x_pels_per_meter: i32,
        bi_y_pels_per_meter: i32,
        bi_clr_used: u32,
        bi_clr_important: u32,
    }

    #[repr(C)]
    struct BitmapInfo {
        bmi_header: BitmapInfoHeader,
        bmi_colors: [u32; 1],
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        fn GetDC(hwnd: isize) -> isize;
        fn ReleaseDC(hwnd: isize, hdc: isize) -> i32;
        fn GetClientRect(hwnd: isize, lp_rect: *mut Rect) -> i32;
        fn GetWindowRect(hwnd: isize, lp_rect: *mut Rect) -> i32;
        fn GetForegroundWindow() -> isize;
        fn GetAncestor(hwnd: isize, ga_flags: u32) -> isize;
        fn MonitorFromWindow(hwnd: isize, dw_flags: u32) -> isize;
        fn GetMonitorInfoW(hmonitor: isize, lpmi: *mut MonitorInfo) -> i32;
    }

    #[link(name = "gdi32")]
    unsafe extern "system" {
        fn CreateCompatibleDC(hdc: isize) -> isize;
        fn DeleteDC(hdc: isize) -> i32;
        fn CreateDIBSection(
            hdc: isize,
            lpbmi: *const BitmapInfo,
            usage: u32,
            ppv_bits: *mut *mut c_void,
            h_section: isize,
            offset: u32,
        ) -> isize;
        fn SelectObject(hdc: isize, h: isize) -> isize;
        fn DeleteObject(ho: isize) -> i32;
        fn BitBlt(
            hdc: isize,
            x: i32,
            y: i32,
            cx: i32,
            cy: i32,
            hdc_src: isize,
            x1: i32,
            y1: i32,
            rop: u32,
        ) -> i32;
    }

    pub fn query_window_extent(hwnd: isize) -> Option<vk::Extent2D> {
        if hwnd == 0 {
            return None;
        }
        let mut rect = Rect {
            left: 0,
            top: 0,
            right: 0,
            bottom: 0,
        };
        // SAFETY: Standard Win32 `GetClientRect`.
        let ok = unsafe { GetClientRect(hwnd, &mut rect) };
        if ok == 0 {
            return None;
        }
        Some(vk::Extent2D {
            width: (rect.right - rect.left).max(0) as u32,
            height: (rect.bottom - rect.top).max(0) as u32,
        })
    }

    pub fn is_window_fullscreen(hwnd: isize) -> bool {
        if hwnd == 0 {
            return false;
        }
        // SAFETY: Standard Win32 monitor/window geometry queries.
        unsafe {
            if GetForegroundWindow() != GetAncestor(hwnd, GA_ROOT) {
                return false;
            }
            let mut wr = Rect {
                left: 0,
                top: 0,
                right: 0,
                bottom: 0,
            };
            if GetWindowRect(hwnd, &mut wr) == 0 {
                return false;
            }
            let mon = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
            if mon == 0 {
                return false;
            }
            let mut mi = MonitorInfo {
                cb_size: core::mem::size_of::<MonitorInfo>() as u32,
                rc_monitor: Rect {
                    left: 0,
                    top: 0,
                    right: 0,
                    bottom: 0,
                },
                rc_work: Rect {
                    left: 0,
                    top: 0,
                    right: 0,
                    bottom: 0,
                },
                dw_flags: 0,
            };
            if GetMonitorInfoW(mon, &mut mi) == 0 {
                return false;
            }
            wr.left <= mi.rc_monitor.left
                && wr.top <= mi.rc_monitor.top
                && wr.right >= mi.rc_monitor.right
                && wr.bottom >= mi.rc_monitor.bottom
        }
    }

    pub struct Win32Presenter {
        hwnd: isize,
        mem_dc: isize,
        dib: isize,
        old_obj: isize,
        dib_bits: *mut u8,
        dib_w: u32,
        dib_h: u32,
    }

    // SAFETY: `Win32Presenter` is guarded by `IcdSwapchain::presenter` mutex.
    unsafe impl Send for Win32Presenter {}

    impl Win32Presenter {
        pub fn new(hwnd: isize) -> Self {
            Self {
                hwnd,
                mem_dc: 0,
                dib: 0,
                old_obj: 0,
                dib_bits: ptr::null_mut(),
                dib_w: 0,
                dib_h: 0,
            }
        }

        fn release_dib(&mut self) {
            // SAFETY: Releasing GDI resources created by `ensure_dib`.
            unsafe {
                if self.mem_dc != 0 && self.old_obj != 0 {
                    SelectObject(self.mem_dc, self.old_obj);
                    self.old_obj = 0;
                }
                if self.dib != 0 {
                    DeleteObject(self.dib);
                    self.dib = 0;
                }
                if self.mem_dc != 0 {
                    DeleteDC(self.mem_dc);
                    self.mem_dc = 0;
                }
            }
            self.dib_bits = ptr::null_mut();
            self.dib_w = 0;
            self.dib_h = 0;
        }

        fn ensure_dib(&mut self, hdc: isize, width: u32, height: u32) -> bool {
            if self.dib != 0 && self.dib_w == width && self.dib_h == height && !self.dib_bits.is_null() {
                return true;
            }
            self.release_dib();
            let bmi = BitmapInfo {
                bmi_header: BitmapInfoHeader {
                    bi_size: core::mem::size_of::<BitmapInfoHeader>() as u32,
                    bi_width: width as i32,
                    bi_height: -(height as i32), // Top-down 32bpp BGRA DIB
                    bi_planes: 1,
                    bi_bit_count: 32,
                    bi_compression: BI_RGB,
                    bi_size_image: width.saturating_mul(height).saturating_mul(4),
                    bi_x_pels_per_meter: 0,
                    bi_y_pels_per_meter: 0,
                    bi_clr_used: 0,
                    bi_clr_important: 0,
                },
                bmi_colors: [0],
            };
            // SAFETY: Creating persistent top-down DIB section and compatible DC.
            unsafe {
                let mem_dc = CreateCompatibleDC(hdc);
                if mem_dc == 0 {
                    return false;
                }
                let mut bits: *mut c_void = ptr::null_mut();
                let dib = CreateDIBSection(mem_dc, &bmi, DIB_RGB_COLORS, &mut bits, 0, 0);
                if dib == 0 || bits.is_null() {
                    DeleteDC(mem_dc);
                    return false;
                }
                let old_obj = SelectObject(mem_dc, dib);
                self.mem_dc = mem_dc;
                self.dib = dib;
                self.old_obj = old_obj;
                self.dib_bits = bits.cast::<u8>();
                self.dib_w = width;
                self.dib_h = height;
                true
            }
        }

        /// Zero-staging present copying directly from a validated raw SHM pointer into `self.dib_bits`.
        ///
        /// # Safety
        /// `src_ptr` must be valid for reads of `src_len` bytes for the duration of this call.
        pub unsafe fn present_from_raw_ptr(
            &mut self,
            width: u32,
            height: u32,
            src_stride: u32,
            format: i32,
            src_ptr: *const u8,
            src_len: usize,
        ) -> vk::Result {
            self.present_with(width, height, |dst, tight_stride| unsafe {
                copy_rows_to_bgra_from_ptr(
                    src_ptr,
                    src_len,
                    src_stride as usize,
                    dst,
                    tight_stride,
                    width as usize,
                    height as usize,
                    is_rgba_format(format),
                )
            })
        }

        pub fn present(
            &mut self,
            width: u32,
            height: u32,
            src_stride: u32,
            format: i32,
            pixels: &[u8],
        ) -> vk::Result {
            self.present_with(width, height, |dst, tight_stride| {
                copy_rows_to_bgra(
                    pixels,
                    src_stride as usize,
                    dst,
                    tight_stride,
                    width as usize,
                    height as usize,
                    is_rgba_format(format),
                )
            })
        }

        fn present_with(
            &mut self,
            width: u32,
            height: u32,
            fill_dst: impl FnOnce(&mut [u8], usize) -> bool,
        ) -> vk::Result {
            if self.hwnd == 0 {
                return vk::Result::ERROR_SURFACE_LOST_KHR;
            }
            let Some(tight_stride) = (width as usize).checked_mul(4) else {
                return vk::Result::ERROR_SURFACE_LOST_KHR;
            };
            let Some(needed) = tight_stride.checked_mul(height as usize) else {
                return vk::Result::ERROR_SURFACE_LOST_KHR;
            };
            // SAFETY: Valid Win32 `HWND` and persistent DIB buffer of `needed` bytes.
            unsafe {
                let hdc = GetDC(self.hwnd);
                if hdc == 0 {
                    return vk::Result::ERROR_SURFACE_LOST_KHR;
                }
                if !self.ensure_dib(hdc, width, height) {
                    ReleaseDC(self.hwnd, hdc);
                    return vk::Result::ERROR_OUT_OF_HOST_MEMORY;
                }
                let dst = core::slice::from_raw_parts_mut(self.dib_bits, needed);
                let copied = fill_dst(dst, tight_stride);
                let ok = if copied {
                    BitBlt(
                        hdc,
                        0,
                        0,
                        width as i32,
                        height as i32,
                        self.mem_dc,
                        0,
                        0,
                        SRCCOPY,
                    ) != 0
                } else {
                    false
                };
                ReleaseDC(self.hwnd, hdc);
                if ok {
                    vk::Result::SUCCESS
                } else {
                    vk::Result::ERROR_SURFACE_LOST_KHR
                }
            }
        }
    }

    impl Drop for Win32Presenter {
        fn drop(&mut self) {
            self.release_dib();
        }
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_rows_500x500_padded_stride_and_swizzle() {
        let w = 500usize;
        let h = 500usize;
        let tight = w * 4;
        let padded = 2048usize; // Simulated 256-byte NVIDIA pitch skew
        let mut src = vec![0xEEu8; padded * h];
        for y in 0..h {
            for x in 0..w {
                let o = y * padded + x * 4;
                src[o] = (x & 0xFF) as u8;
                src[o + 1] = (y & 0xFF) as u8;
                src[o + 2] = ((x ^ y) & 0xFF) as u8;
                src[o + 3] = 0xFF;
            }
        }
        let mut dst = vec![0u8; tight * h];
        assert!(copy_rows_to_bgra(&src, padded, &mut dst, tight, w, h, false));
        assert_eq!(dst[0], 0);
        assert_eq!(dst[3], 0xFF);

        let mut swizzled = vec![0u8; tight * h];
        assert!(copy_rows_to_bgra(&dst, tight, &mut swizzled, tight, w, h, true));
        assert_eq!(swizzled[0], dst[2]);
        assert_eq!(swizzled[2], dst[0]);

        // Verify streaming VMOVNTDQA+VPSHUFB path matches reference for tight, padded, and unaligned widths.
        let mut simd_raw = vec![0u8; tight * h];
        assert!(unsafe {
            copy_rows_to_bgra_from_ptr(src.as_ptr(), src.len(), padded, &mut simd_raw, tight, w, h, false)
        });
        assert_eq!(simd_raw, dst);

        let mut simd_swiz = vec![0u8; tight * h];
        assert!(unsafe {
            copy_rows_to_bgra_from_ptr(dst.as_ptr(), dst.len(), tight, &mut simd_swiz, tight, w, h, true)
        });
        assert_eq!(simd_swiz, swizzled);

        // Odd width (1853px, non-32B-multiple row) and non-32B-aligned source offset (+4B, +1B).
        let odd_len = 1853 * 4;
        let odd_src: Vec<u8> = (0..odd_len + 32).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
        for start_off in [0usize, 4, 12, 20, 1] {
            let mut got = vec![0u8; odd_len];
            unsafe {
                stream_copy_from_shm(odd_src.as_ptr().add(start_off), got.as_mut_ptr(), odd_len, true);
            }
            for px in 0..1853 {
                let s = start_off + px * 4;
                let d = px * 4;
                assert_eq!(got[d], odd_src[s + 2]);
                assert_eq!(got[d + 1], odd_src[s + 1]);
                assert_eq!(got[d + 2], odd_src[s]);
                assert_eq!(got[d + 3], odd_src[s + 3]);
            }
        }
    }

    #[test]
    fn frame_pacer_fifo_timeout_and_mailbox_semantics() {
        let mut pacer = FramePacer::new(3, vk::PresentModeKHR::FIFO, 2);
        let t0 = Instant::now();
        // Frame 1 acquires slot 0 immediately.
        assert_eq!(
            pacer.poll_acquire(t0, None, false, 0, 120_000, 0, 1000, 0, false),
            AcquireDecision::Ready { image_index: 0 }
        );
        pacer.record_present(0, 1, 100);

        // Immediately after (0 ns elapsed), timeout=0 MUST return NotReady due to 120Hz VSync interval!
        assert_eq!(
            pacer.poll_acquire(t0, Some(t0), true, 0, 120_000, 0, 1000, 0, false),
            AcquireDecision::NotReady
        );
        // After 10 ms (> 8.33 ms at 120Hz), slot 1 is acquired.
        let t1 = t0 + Duration::from_millis(10);
        assert_eq!(
            pacer.poll_acquire(t1, None, false, 0, 120_000, 0, 1000, 0, false),
            AcquireDecision::Ready { image_index: 1 }
        );
        pacer.record_present(1, 2, 200);

        // Now 2 frames are in-flight (`max_in_flight = 2`) with timeline=0 -> backpressured!
        let t2 = t1 + Duration::from_millis(10);
        assert_eq!(
            pacer.poll_acquire(t2, Some(t2), false, 0, 120_000, 0, 1000, 0, false),
            AcquireDecision::TimedOut
        );
        // Once encoder signals `encode_done_val(1) = 2`, slot 2 acquires cleanly!
        assert_eq!(
            pacer.poll_acquire(t2, None, false, 2, 120_000, 0, 1000, 0, false),
            AcquireDecision::Ready { image_index: 2 }
        );
    }

    #[test]
    fn hybrid_present_debounce_requires_three_frames() {
        let mut h = HybridPromoteState::default();
        assert!(!h.update(true));
        assert!(!h.update(true));
        assert!(h.update(true)); // 3rd consecutive frame promotes
        assert!(h.update(false));
        assert!(h.update(true)); // Resets counter
        assert!(h.update(false));
        assert!(h.update(false));
        assert!(!h.update(false)); // 3rd consecutive frame demotes
    }

    #[test]
    fn headless_surface_lifecycle_and_proc_addrs() {
        let ci = vk::HeadlessSurfaceCreateInfoEXT::default();
        let mut surface = vk::SurfaceKHR::null();
        // SAFETY: Valid pointers for headless surface test.
        let res = unsafe {
            vk_create_headless_surface_ext(vk::Instance::null(), &ci, ptr::null(), &mut surface)
        };
        assert_eq!(res, vk::Result::SUCCESS);
        assert_ne!(surface, vk::SurfaceKHR::null());
        // SAFETY: Valid `surface` just created above.
        unsafe { vk_destroy_surface_khr(vk::Instance::null(), surface, ptr::null()) };
        // Double destroy must be a safe no-op.
        unsafe { vk_destroy_surface_khr(vk::Instance::null(), surface, ptr::null()) };

        for name in [
            "vkCreateSwapchainKHR",
            "vkDestroySwapchainKHR",
            "vkGetSwapchainImagesKHR",
            "vkAcquireNextImageKHR",
            "vkAcquireNextImage2KHR",
            "vkQueuePresentKHR",
            "vkWaitForPresentKHR",
            "vkGetRefreshCycleDurationGOOGLE",
            "vkGetPastPresentationTimingGOOGLE",
        ] {
            assert!(!get_device_proc_addr(name).is_null(), "missing {name}");
        }
    }
}

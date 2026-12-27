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
#[cfg(target_os = "windows")]
use helios_proto::opcodes::OP_WSI_SET_CURSOR;
use helios_proto::present::{
    decompress_pixels_rle4, PresentMode, WsiAcquireSyncReq, WsiCreateSwapchainReq,
    WsiCreateSwapchainResp, WsiDestroySwapchainReq, WsiPresentReq, WsiPresentResp,
    WsiWaitForPresentReq, PIXEL_ENCODING_RLE4, PRESENT_FLAG_DEMOTE_DESKTOP,
    WSI_PRESENT_FLAG_ALLOW_RLE4, WSI_PRESENT_FLAG_ALLOW_SHM_DELTA, WSI_PRESENT_FLAG_ASYNC_READBACK,
    WSI_PRESENT_FLAG_FULL_FRAME,
};
#[cfg(target_os = "windows")]
use helios_proto::present::WsiSetCursorReq;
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
    ("VK_EXT_swapchain_colorspace", 4),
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
    ("VK_KHR_swapchain_mutable_format", 1),
    ("VK_KHR_present_id", 1),
    ("VK_KHR_present_wait", 1),
    ("VK_GOOGLE_display_timing", 1),
    #[cfg(target_os = "windows")]
    ("VK_EXT_full_screen_exclusive", 4),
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
    vk::SurfaceFormatKHR {
        format: vk::Format::A2B10G10R10_UNORM_PACK32,
        color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
    },
    vk::SurfaceFormatKHR {
        format: vk::Format::A2B10G10R10_UNORM_PACK32,
        color_space: vk::ColorSpaceKHR::HDR10_ST2084_EXT,
    },
    vk::SurfaceFormatKHR {
        format: vk::Format::R16G16B16A16_SFLOAT,
        color_space: vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT,
    },
    vk::SurfaceFormatKHR {
        format: vk::Format::R16G16B16A16_SFLOAT,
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
        #[cfg(target_os = "windows")]
        "vkGetPhysicalDeviceSurfacePresentModes2EXT" => {
            vk_get_physical_device_surface_present_modes2_ext as *mut c_void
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
        #[cfg(target_os = "windows")]
        "vkAcquireFullScreenExclusiveModeEXT" => {
            vk_acquire_full_screen_exclusive_mode_ext as *mut c_void
        }
        #[cfg(target_os = "windows")]
        "vkReleaseFullScreenExclusiveModeEXT" => {
            vk_release_full_screen_exclusive_mode_ext as *mut c_void
        }
        #[cfg(target_os = "windows")]
        "vkGetDeviceGroupSurfacePresentModes2EXT" => {
            vk_get_device_group_surface_present_modes2_ext as *mut c_void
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

/// Per-present local timing split (`BAR2/decode copy` vs `Win32 BitBlt` + worker threads).
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct PresentTiming {
    pub copy_ms: f64,
    pub blt_ms: f64,
    pub threads: usize,
}

#[cfg(target_os = "linux")]
mod linux_wayland;
#[cfg(target_os = "linux")]
mod linux_xcb;
mod pacer;
mod parallel_copy;
mod pixels;
mod present;
mod readback_shm;
mod surface;
mod swapchain;
#[cfg(test)]
mod tests;
#[cfg(target_os = "windows")]
mod win32;

pub use pacer::{AcquireDecision, FramePacer, HybridPromoteState};
#[allow(unused_imports)]
use parallel_copy::*;
pub(crate) use pixels::stream_copy_from_shm;
#[allow(unused_imports)]
use pixels::*;
#[allow(unused_imports)]
use present::*;
pub(crate) use surface::enumerate_slice;
#[allow(unused_imports)]
use surface::*;
#[allow(unused_imports)]
use swapchain::*;

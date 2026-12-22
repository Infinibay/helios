//! Vulkan WSI surface creation/destruction and surface capability/presentation queries.

use super::*;

// ---------------------------------------------------------------------------
// Surface creation & destruction
// ---------------------------------------------------------------------------

pub(crate) unsafe extern "system" fn vk_create_headless_surface_ext(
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
pub(crate) unsafe extern "system" fn vk_create_wayland_surface_khr(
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
pub(crate) unsafe extern "system" fn vk_create_xcb_surface_khr(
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
pub(crate) unsafe extern "system" fn vk_create_xlib_surface_khr(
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
pub(crate) unsafe extern "system" fn vk_create_win32_surface_khr(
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

pub(crate) unsafe extern "system" fn vk_destroy_surface_khr(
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

pub(crate) unsafe extern "system" fn vk_get_physical_device_surface_support_khr(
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
pub(crate) unsafe extern "system" fn vk_get_physical_device_wayland_presentation_support_khr(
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
pub(crate) unsafe extern "system" fn vk_get_physical_device_xcb_presentation_support_khr(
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
pub(crate) unsafe extern "system" fn vk_get_physical_device_xlib_presentation_support_khr(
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
pub(crate) unsafe extern "system" fn vk_get_physical_device_win32_presentation_support_khr(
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

pub(super) fn query_surface_caps(target: SurfaceTarget) -> vk::SurfaceCapabilitiesKHR {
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
            | vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::STORAGE,
    }
}

pub(crate) unsafe extern "system" fn vk_get_physical_device_surface_capabilities_khr(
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

pub(crate) unsafe extern "system" fn vk_get_physical_device_surface_capabilities2_khr(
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
            #[cfg(target_os = "windows")]
            if let Some(fse) =
                crate::find_pnext_mut::<vk::SurfaceCapabilitiesFullScreenExclusiveEXT<'_>>(
                    (*p_surface_capabilities).p_next,
                    vk::StructureType::SURFACE_CAPABILITIES_FULL_SCREEN_EXCLUSIVE_EXT,
                )
            {
                fse.full_screen_exclusive_supported = vk::TRUE;
            }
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

pub(crate) unsafe extern "system" fn vk_get_physical_device_surface_formats_khr(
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

pub(crate) unsafe extern "system" fn vk_get_physical_device_surface_formats2_khr(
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

pub(crate) unsafe extern "system" fn vk_get_physical_device_surface_present_modes_khr(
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

#[cfg(target_os = "windows")]
pub(crate) unsafe extern "system" fn vk_get_physical_device_surface_present_modes2_ext(
    _physical_device: vk::PhysicalDevice,
    p_surface_info: *const vk::PhysicalDeviceSurfaceInfo2KHR<'_>,
    p_present_mode_count: *mut u32,
    p_present_modes: *mut vk::PresentModeKHR,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if p_surface_info.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_surface_info` checked non-null above.
        let info = unsafe { &*p_surface_info };
        if unsafe { inspect_surface(info.surface).is_none() } {
            return vk::Result::ERROR_SURFACE_LOST_KHR;
        }
        unsafe {
            enumerate_slice(
                SUPPORTED_PRESENT_MODES,
                p_present_mode_count,
                p_present_modes,
            )
        }
    })
}

#[cfg(target_os = "windows")]
pub(crate) unsafe extern "system" fn vk_acquire_full_screen_exclusive_mode_ext(
    _device: vk::Device,
    swapchain: vk::SwapchainKHR,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if swapchain == vk::SwapchainKHR::null() {
            vk::Result::ERROR_INITIALIZATION_FAILED
        } else {
            vk::Result::SUCCESS
        }
    })
}

#[cfg(target_os = "windows")]
pub(crate) unsafe extern "system" fn vk_release_full_screen_exclusive_mode_ext(
    _device: vk::Device,
    swapchain: vk::SwapchainKHR,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if swapchain == vk::SwapchainKHR::null() {
            vk::Result::ERROR_INITIALIZATION_FAILED
        } else {
            vk::Result::SUCCESS
        }
    })
}

#[cfg(target_os = "windows")]
pub(crate) unsafe extern "system" fn vk_get_device_group_surface_present_modes2_ext(
    _device: vk::Device,
    p_surface_info: *const vk::PhysicalDeviceSurfaceInfo2KHR<'_>,
    p_modes: *mut vk::DeviceGroupPresentModeFlagsKHR,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if p_surface_info.is_null() || p_modes.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let info = unsafe { &*p_surface_info };
        if unsafe { inspect_surface(info.surface).is_none() } {
            return vk::Result::ERROR_SURFACE_LOST_KHR;
        }
        unsafe {
            *p_modes = vk::DeviceGroupPresentModeFlagsKHR::LOCAL;
        }
        vk::Result::SUCCESS
    })
}

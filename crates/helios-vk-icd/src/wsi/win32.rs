//! Windows Win32 persistent `CreateDIBSection` + `BitBlt` presenter.

use super::pixels::{copy_rows_to_bgra, copy_rows_to_bgra_from_ptr, is_rgba_format};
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
        if self.dib != 0 && self.dib_w == width && self.dib_h == height && !self.dib_bits.is_null()
        {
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

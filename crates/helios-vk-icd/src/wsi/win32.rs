//! Windows Win32 persistent `CreateDIBSection` + `BitBlt` presenter.

use super::parallel_copy::parallel_copy_rows_format_from_shm;
use super::pixels::{copy_rows_format_to_bgra, decode_rle4_format_to_bgra};
use super::PresentTiming;
use ash::vk;
use std::ffi::c_void;
use std::ptr;
use std::time::Instant;

const BI_RGB: u32 = 0;
const DIB_RGB_COLORS: u32 = 0;
const SRCCOPY: u32 = 0x00CC_0020;
const MONITOR_DEFAULTTONEAREST: u32 = 2;
const GA_ROOT: u32 = 2;
const CURSOR_SHOWING: u32 = 0x0000_0001;
const MAX_CURSOR_DIM: u32 = helios_shm::MAX_HPRS_CURSOR_DIM as u32;

#[repr(C)]
struct Point {
    x: i32,
    y: i32,
}

#[repr(C)]
struct CursorInfo {
    cb_size: u32,
    flags: u32,
    h_cursor: isize,
    pt_screen_pos: Point,
}

#[repr(C)]
struct IconInfo {
    f_icon: i32,
    x_hotspot: u32,
    y_hotspot: u32,
    hbm_mask: isize,
    hbm_color: isize,
}

#[repr(C)]
struct Bitmap {
    bm_type: i32,
    bm_width: i32,
    bm_height: i32,
    bm_width_bytes: i32,
    bm_planes: u16,
    bm_bits_pixel: u16,
    bm_bits: *mut c_void,
}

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
    fn GetCursorInfo(pci: *mut CursorInfo) -> i32;
    fn GetIconInfo(hicon: isize, piconinfo: *mut IconInfo) -> i32;
}

#[link(name = "gdi32")]
unsafe extern "system" {
    fn CreateCompatibleDC(hdc: isize) -> isize;
    fn DeleteDC(hdc: isize) -> i32;
    fn GetObjectW(h: isize, c: i32, pv: *mut c_void) -> i32;
    fn GetDIBits(
        hdc: isize,
        hbm: isize,
        start: u32,
        c_lines: u32,
        lpv_bits: *mut c_void,
        lpbmi: *mut BitmapInfo,
        usage: u32,
    ) -> i32;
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
    has_presented: bool,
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
            has_presented: false,
        }
    }

    #[inline]
    pub fn needs_full_frame(&self) -> bool {
        !self.has_presented || self.dib == 0 || self.dib_bits.is_null()
    }

    /// Forces the next `ReadbackShm` present to upload a full `0..height` frame (e.g. after
    /// `Hybrid` demotion `DirectZeroCopy -> ReadbackShm` on Alt-Tab / un-fullscreen).
    #[inline]
    pub fn invalidate_for_full_frame(&mut self) {
        self.has_presented = false;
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
        self.has_presented = false;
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

    /// Zero-staging present copying rows `[y0..y1)` directly from a validated raw `COHERENT_SHM`
    /// pointer into `self.dib_bits` using the parallel striped BAR2 reader pool + partial `BitBlt`.
    ///
    /// # Safety
    /// `src_ptr` must be valid for reads of `src_len` bytes for the duration of this call.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn present_from_raw_ptr_rect(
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
    ) -> (vk::Result, PresentTiming) {
        let y0 = y0.min(height);
        let y1 = y1.min(height);
        self.present_rect_with(width, height, y0, y1, |dst_band, tight_stride| {
            let band_rows = (y1 - y0) as usize;
            let Some(src_off) = (y0 as usize).checked_mul(src_stride as usize) else {
                return (false, 1);
            };
            if src_off > src_len {
                return (false, 1);
            }
            // SAFETY: `src_off <= src_len`, caller guarantees `src_ptr` valid for `src_len`.
            unsafe {
                parallel_copy_rows_format_from_shm(
                    src_ptr.add(src_off),
                    src_len - src_off,
                    src_stride as usize,
                    dst_band,
                    tight_stride,
                    width as usize,
                    band_rows,
                    format,
                    cached_wb,
                )
            }
        })
    }

    /// Zero-staging RLE4 present decoding rows `[y0..y1)` directly into `self.dib_bits` with fused
    /// RGBA→BGRA swizzle + partial `BitBlt`.
    pub fn present_rle4_rect(
        &mut self,
        width: u32,
        height: u32,
        y0: u32,
        y1: u32,
        format: i32,
        encoded: &[u8],
    ) -> (vk::Result, PresentTiming) {
        let y0 = y0.min(height);
        let y1 = y1.min(height);
        self.present_rect_with(width, height, y0, y1, |dst_band, _tight_stride| {
            let ok = decode_rle4_format_to_bgra(
                encoded,
                dst_band,
                width as usize,
                (y1 - y0) as usize,
                format,
            );
            (ok, 1)
        })
    }

    pub fn present(
        &mut self,
        width: u32,
        height: u32,
        src_stride: u32,
        format: i32,
        pixels: &[u8],
    ) -> (vk::Result, PresentTiming) {
        self.present_rect_with(width, height, 0, height, |dst, tight_stride| {
            let ok = copy_rows_format_to_bgra(
                pixels,
                src_stride as usize,
                dst,
                tight_stride,
                width as usize,
                height as usize,
                format,
            );
            (ok, 1)
        })
    }

    fn present_rect_with(
        &mut self,
        width: u32,
        height: u32,
        y0: u32,
        y1: u32,
        fill_dst: impl FnOnce(&mut [u8], usize) -> (bool, usize),
    ) -> (vk::Result, PresentTiming) {
        if self.hwnd == 0 {
            return (vk::Result::ERROR_SURFACE_LOST_KHR, PresentTiming::default());
        }
        let y0 = y0.min(height);
        let y1 = y1.min(height);
        if y0 >= y1
            && self.has_presented
            && self.dib != 0
            && self.dib_w == width
            && self.dib_h == height
        {
            return (vk::Result::SUCCESS, PresentTiming::default());
        }
        let Some(tight_stride) = (width as usize).checked_mul(4) else {
            return (vk::Result::ERROR_SURFACE_LOST_KHR, PresentTiming::default());
        };
        let Some(needed) = tight_stride.checked_mul(height as usize) else {
            return (vk::Result::ERROR_SURFACE_LOST_KHR, PresentTiming::default());
        };
        let prof = crate::helios_profile_enabled();
        // SAFETY: Valid Win32 `HWND` and persistent DIB buffer of `needed` bytes.
        unsafe {
            let hdc = GetDC(self.hwnd);
            if hdc == 0 {
                return (vk::Result::ERROR_SURFACE_LOST_KHR, PresentTiming::default());
            }
            if !self.ensure_dib(hdc, width, height) {
                ReleaseDC(self.hwnd, hdc);
                return (
                    vk::Result::ERROR_OUT_OF_HOST_MEMORY,
                    PresentTiming::default(),
                );
            }
            let band_h = y1.saturating_sub(y0);
            if band_h == 0 {
                ReleaseDC(self.hwnd, hdc);
                return (vk::Result::SUCCESS, PresentTiming::default());
            }
            let band_start = (y0 as usize) * tight_stride;
            let band_end = (y1 as usize) * tight_stride;
            debug_assert!(band_end <= needed);
            let dst = core::slice::from_raw_parts_mut(self.dib_bits, needed);
            let t_copy = prof.then(Instant::now);
            let (copied, threads) = fill_dst(&mut dst[band_start..band_end], tight_stride);
            let copy_ms = t_copy.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
            let t_blt = prof.then(Instant::now);
            let ok = if copied {
                BitBlt(
                    hdc,
                    0,
                    y0 as i32,
                    width as i32,
                    band_h as i32,
                    self.mem_dc,
                    0,
                    y0 as i32,
                    SRCCOPY,
                ) != 0
            } else {
                false
            };
            let blt_ms = t_blt.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
            ReleaseDC(self.hwnd, hdc);
            if ok {
                self.has_presented = true;
                (
                    vk::Result::SUCCESS,
                    PresentTiming {
                        copy_ms,
                        blt_ms,
                        threads,
                    },
                )
            } else {
                (
                    vk::Result::ERROR_SURFACE_LOST_KHR,
                    PresentTiming {
                        copy_ms,
                        blt_ms,
                        threads,
                    },
                )
            }
        }
    }
}

impl Drop for Win32Presenter {
    fn drop(&mut self) {
        self.release_dib();
    }
}

/// Captured Windows cursor shape ready for `OP_WSI_SET_CURSOR` (`RGBA8`).
pub(super) struct Win32CursorShape {
    pub visible: bool,
    pub width: u16,
    pub height: u16,
    pub hotspot_x: u16,
    pub hotspot_y: u16,
    pub rgba: Vec<u8>,
}

fn read_hbitmap_bgra32(hdc: isize, hbm: isize, w: u32, h: u32) -> Option<Vec<u8>> {
    let byte_len = (w as usize).checked_mul(h as usize)?.checked_mul(4)?;
    let mut buf = vec![0u8; byte_len];
    let mut bmi = BitmapInfo {
        bmi_header: BitmapInfoHeader {
            bi_size: std::mem::size_of::<BitmapInfoHeader>() as u32,
            bi_width: w as i32,
            bi_height: -(h as i32), // top-down
            bi_planes: 1,
            bi_bit_count: 32,
            bi_compression: BI_RGB,
            bi_size_image: 0,
            bi_x_pels_per_meter: 0,
            bi_y_pels_per_meter: 0,
            bi_clr_used: 0,
            bi_clr_important: 0,
        },
        bmi_colors: [0],
    };
    // SAFETY: `buf` is sized for `w * h * 4` bytes matching top-down 32-bit `BI_RGB`.
    let scanlines = unsafe {
        GetDIBits(
            hdc,
            hbm,
            0,
            h,
            buf.as_mut_ptr().cast::<c_void>(),
            &mut bmi,
            DIB_RGB_COLORS,
        )
    };
    if scanlines <= 0 {
        return None;
    }
    Some(buf)
}

fn downsample_cursor_if_needed(
    w: u32,
    h: u32,
    hx: u32,
    hy: u32,
    rgba: Vec<u8>,
) -> (u16, u16, u16, u16, Vec<u8>) {
    if w <= MAX_CURSOR_DIM && h <= MAX_CURSOR_DIM {
        return (
            w as u16,
            h as u16,
            hx.min(w.saturating_sub(1)) as u16,
            hy.min(h.saturating_sub(1)) as u16,
            rgba,
        );
    }
    let scale = (w.max(h) as f32) / (MAX_CURSOR_DIM as f32);
    let nw = ((w as f32 / scale).round() as u32).clamp(1, MAX_CURSOR_DIM);
    let nh = ((h as f32 / scale).round() as u32).clamp(1, MAX_CURSOR_DIM);
    let mut out = vec![0u8; (nw as usize) * (nh as usize) * 4];
    for dy in 0..nh {
        let sy = ((dy as u64 * h as u64) / nh as u64).min(h as u64 - 1) as usize;
        for dx in 0..nw {
            let sx = ((dx as u64 * w as u64) / nw as u64).min(w as u64 - 1) as usize;
            let s_off = (sy * w as usize + sx) * 4;
            let d_off = (dy as usize * nw as usize + dx as usize) * 4;
            out[d_off..d_off + 4].copy_from_slice(&rgba[s_off..s_off + 4]);
        }
    }
    let nhx = ((hx as u64 * nw as u64) / w.max(1) as u64).min(nw as u64 - 1) as u16;
    let nhy = ((hy as u64 * nh as u64) / h.max(1) as u64).min(nh as u64 - 1) as u16;
    (nw as u16, nh as u16, nhx, nhy, out)
}

fn extract_hcursor_rgba(h_cursor: isize) -> Option<Win32CursorShape> {
    if h_cursor == 0 {
        return None;
    }
    let mut ii = IconInfo {
        f_icon: 0,
        x_hotspot: 0,
        y_hotspot: 0,
        hbm_mask: 0,
        hbm_color: 0,
    };
    // SAFETY: Standard Win32 `GetIconInfo`. Returned GDI bitmaps are always deleted below.
    if unsafe { GetIconInfo(h_cursor, &mut ii) } == 0 {
        return None;
    }
    struct IconGuard(isize, isize);
    impl Drop for IconGuard {
        fn drop(&mut self) {
            unsafe {
                if self.0 != 0 {
                    DeleteObject(self.0);
                }
                if self.1 != 0 {
                    DeleteObject(self.1);
                }
            }
        }
    }
    let _guard = IconGuard(ii.hbm_mask, ii.hbm_color);

    // SAFETY: Screen DC is released before returning.
    let hdc = unsafe { GetDC(0) };
    if hdc == 0 {
        return None;
    }
    struct DcGuard(isize);
    impl Drop for DcGuard {
        fn drop(&mut self) {
            unsafe {
                ReleaseDC(0, self.0);
            }
        }
    }
    let _dc_guard = DcGuard(hdc);

    if ii.hbm_color != 0 {
        let mut bm = Bitmap {
            bm_type: 0,
            bm_width: 0,
            bm_height: 0,
            bm_width_bytes: 0,
            bm_planes: 0,
            bm_bits_pixel: 0,
            bm_bits: ptr::null_mut(),
        };
        // SAFETY: `GetObjectW` writes `size_of::<Bitmap>()` bytes into `bm`.
        let got = unsafe {
            GetObjectW(
                ii.hbm_color,
                std::mem::size_of::<Bitmap>() as i32,
                (&mut bm as *mut Bitmap).cast::<c_void>(),
            )
        };
        if got <= 0 || bm.bm_width <= 0 || bm.bm_height <= 0 {
            return None;
        }
        let w = bm.bm_width as u32;
        let h = bm.bm_height as u32;
        if w > 512 || h > 512 {
            return None;
        }
        let mut rgba = read_hbitmap_bgra32(hdc, ii.hbm_color, w, h)?;
        let has_alpha = rgba.as_chunks::<4>().0.iter().any(|px| px[3] != 0);
        if has_alpha {
            for px in rgba.as_chunks_mut::<4>().0.iter_mut() {
                px.swap(0, 2); // BGRA -> RGBA
            }
        } else if ii.hbm_mask != 0 {
            let mask = read_hbitmap_bgra32(hdc, ii.hbm_mask, w, h)?;
            for (px, m) in rgba
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(mask.as_chunks::<4>().0.iter())
            {
                let transparent = (m[0] | m[1] | m[2]) != 0;
                if transparent {
                    *px = [0, 0, 0, 0];
                } else {
                    px.swap(0, 2);
                    px[3] = 255;
                }
            }
        } else {
            for px in rgba.as_chunks_mut::<4>().0.iter_mut() {
                px.swap(0, 2);
                px[3] = 255;
            }
        }
        let (cw, ch, hx, hy, final_rgba) =
            downsample_cursor_if_needed(w, h, ii.x_hotspot, ii.y_hotspot, rgba);
        return Some(Win32CursorShape {
            visible: true,
            width: cw,
            height: ch,
            hotspot_x: hx,
            hotspot_y: hy,
            rgba: final_rgba,
        });
    }

    if ii.hbm_mask != 0 {
        let mut bm = Bitmap {
            bm_type: 0,
            bm_width: 0,
            bm_height: 0,
            bm_width_bytes: 0,
            bm_planes: 0,
            bm_bits_pixel: 0,
            bm_bits: ptr::null_mut(),
        };
        // SAFETY: `GetObjectW` writes `size_of::<Bitmap>()` bytes into `bm`.
        let got = unsafe {
            GetObjectW(
                ii.hbm_mask,
                std::mem::size_of::<Bitmap>() as i32,
                (&mut bm as *mut Bitmap).cast::<c_void>(),
            )
        };
        if got <= 0 || bm.bm_width <= 0 || bm.bm_height < 2 {
            return None;
        }
        let w = bm.bm_width as u32;
        let full_h = bm.bm_height as u32;
        let h = full_h / 2;
        if w > 512 || h == 0 || h > 512 {
            return None;
        }
        let mask_bgra = read_hbitmap_bgra32(hdc, ii.hbm_mask, w, full_h)?;
        let plane_pixels = (w as usize) * (h as usize);
        let chunks = mask_bgra.as_chunks::<4>().0;
        let mut rgba = vec![0u8; plane_pixels * 4];
        for i in 0..plane_pixels {
            let and_m = chunks[i];
            let xor_m = chunks[plane_pixels + i];
            let and_one = (and_m[0] | and_m[1] | and_m[2]) != 0;
            let xor_one = (xor_m[0] | xor_m[1] | xor_m[2]) != 0;
            let px = match (and_one, xor_one) {
                (false, false) => [0, 0, 0, 255],       // opaque black
                (false, true) => [255, 255, 255, 255],  // opaque white
                (true, false) => [0, 0, 0, 0],          // transparent
                (true, true) => [255, 255, 255, 255],   // inverted (e.g. I-beam) -> visible white
            };
            let o = i * 4;
            rgba[o..o + 4].copy_from_slice(&px);
        }
        let (cw, ch, hx, hy, final_rgba) =
            downsample_cursor_if_needed(w, h, ii.x_hotspot, ii.y_hotspot, rgba);
        return Some(Win32CursorShape {
            visible: true,
            width: cw,
            height: ch,
            hotspot_x: hx,
            hotspot_y: hy,
            rgba: final_rgba,
        });
    }

    None
}

/// Polls Windows cursor visibility & `HCURSOR` (~2 µs on no-change) and returns a new
/// `Win32CursorShape` ONLY when visibility or cursor handle changed.
pub(super) fn capture_win32_cursor_if_changed(
    last: &mut Option<(bool, usize)>,
) -> Option<Win32CursorShape> {
    let mut ci = CursorInfo {
        cb_size: std::mem::size_of::<CursorInfo>() as u32,
        flags: 0,
        h_cursor: 0,
        pt_screen_pos: Point { x: 0, y: 0 },
    };
    // SAFETY: Standard Win32 `GetCursorInfo` with `cbSize` initialized.
    if unsafe { GetCursorInfo(&mut ci) } == 0 {
        return None;
    }
    let visible = (ci.flags & CURSOR_SHOWING) != 0 && ci.h_cursor != 0;
    let key = (visible, if visible { ci.h_cursor as usize } else { 0 });
    if *last == Some(key) {
        return None;
    }
    *last = Some(key);
    if !visible {
        return Some(Win32CursorShape {
            visible: false,
            width: 0,
            height: 0,
            hotspot_x: 0,
            hotspot_y: 0,
            rgba: Vec::new(),
        });
    }
    extract_hcursor_rgba(ci.h_cursor).or(Some(Win32CursorShape {
        visible: false,
        width: 0,
        height: 0,
        hotspot_x: 0,
        hotspot_y: 0,
        rgba: Vec::new(),
    }))
}

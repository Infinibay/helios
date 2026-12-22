//! Linux XCB / Xlib dynamic presenter (`libxcb.so.1` + optional `libX11-xcb.so.1`).

use super::linux_wayland::linux_dl;
use super::pixels::{copy_rows_format_to_bgra, is_hdr_or_10bit_format, is_rgba_format};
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
    create_gc: unsafe extern "C" fn(*mut c_void, u32, u32, u32, *const c_void) -> XcbVoidCookie,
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
                get_maximum_request_length: linux_dl::sym(lib, b"xcb_get_maximum_request_length\0"),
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
        let needs_convert = is_rgba_format(format) || is_hdr_or_10bit_format(format);
        let force_opaque = self.depth == 32 && !self.use_alpha;
        let data: &[u8] = if !needs_convert && !force_opaque && src_stride as usize == tight_stride
        {
            if pixels.len() < needed {
                return vk::Result::ERROR_SURFACE_LOST_KHR;
            }
            &pixels[..needed]
        } else {
            if self.staging.len() != needed {
                self.staging.resize(needed, 0);
            }
            if !copy_rows_format_to_bgra(
                pixels,
                src_stride as usize,
                &mut self.staging,
                tight_stride,
                w,
                h,
                format,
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

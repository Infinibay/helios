//! Pure Win32 FFI visible window (`TestWindow`) for Vulkan / DX11 / DX10 / DX12 / OpenGL WSI tests.
//!
//! On non-Windows platforms, exposes the same API surface as a compiling stub.

use std::ffi::c_void;

#[cfg(windows)]
mod platform {
    use std::ffi::c_void;
    use std::ptr;
    use std::sync::OnceLock;

    type Hwnd = *mut c_void;
    type Hinstance = *mut c_void;
    type Hdc = *mut c_void;
    type Hicon = *mut c_void;
    type Hcursor = *mut c_void;
    type Hbrush = *mut c_void;
    type Hmenu = *mut c_void;
    type Atom = u16;
    type Bool = i32;
    type Dword = u32;
    type Uint = u32;
    type Wparam = usize;
    type Lparam = isize;
    type Lresult = isize;

    type WndProc = unsafe extern "system" fn(Hwnd, Uint, Wparam, Lparam) -> Lresult;

    const CS_VREDRAW: Uint = 0x0001;
    const CS_HREDRAW: Uint = 0x0002;
    const CS_OWNDC: Uint = 0x0020;

    const WS_OVERLAPPED: Dword = 0x0000_0000;
    const WS_CAPTION: Dword = 0x00C0_0000;
    const WS_SYSMENU: Dword = 0x0008_0000;
    const WS_THICKFRAME: Dword = 0x0004_0000;
    const WS_MINIMIZEBOX: Dword = 0x0002_0000;
    const WS_MAXIMIZEBOX: Dword = 0x0001_0000;
    const WS_OVERLAPPEDWINDOW: Dword =
        WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_THICKFRAME | WS_MINIMIZEBOX | WS_MAXIMIZEBOX;
    const WS_POPUP: Dword = 0x8000_0000;
    const WS_VISIBLE: Dword = 0x1000_0000;

    const WS_EX_APPWINDOW: Dword = 0x0004_0000;

    const SW_SHOW: i32 = 5;
    const PM_REMOVE: Uint = 0x0001;
    const WM_DESTROY: Uint = 0x0002;
    const WM_CLOSE: Uint = 0x0010;
    const WM_QUIT: Uint = 0x0012;

    const GWL_STYLE: i32 = -16;
    const SWP_NOZORDER: Uint = 0x0004;
    const SWP_NOACTIVATE: Uint = 0x0010;
    const SWP_FRAMECHANGED: Uint = 0x0020;
    const SWP_SHOWWINDOW: Uint = 0x0040;
    const SM_CXSCREEN: i32 = 0;
    const SM_CYSCREEN: i32 = 1;

    const IDC_ARROW: *const u16 = 32512usize as *const u16;

    #[repr(C)]
    struct WndClassW {
        style: Uint,
        lpfn_wnd_proc: WndProc,
        cb_cls_extra: i32,
        cb_wnd_extra: i32,
        h_instance: Hinstance,
        h_icon: Hicon,
        h_cursor: Hcursor,
        hbr_background: Hbrush,
        lpsz_menu_name: *const u16,
        lpsz_class_name: *const u16,
    }

    #[repr(C)]
    struct Point {
        x: i32,
        y: i32,
    }

    #[repr(C)]
    struct Msg {
        hwnd: Hwnd,
        message: Uint,
        w_param: Wparam,
        l_param: Lparam,
        time: Dword,
        pt: Point,
        l_private: Dword,
    }

    #[repr(C)]
    struct Rect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(lp_module_name: *const u16) -> Hinstance;
        fn GetLastError() -> Dword;
    }

    #[link(name = "user32")]
    extern "system" {
        fn RegisterClassW(lp_wnd_class: *const WndClassW) -> Atom;
        fn LoadCursorW(h_instance: Hinstance, lp_cursor_name: *const u16) -> Hcursor;
        fn AdjustWindowRectEx(
            lp_rect: *mut Rect,
            dw_style: Dword,
            b_menu: Bool,
            dw_ex_style: Dword,
        ) -> Bool;
        fn CreateWindowExW(
            dw_ex_style: Dword,
            lp_class_name: *const u16,
            lp_window_name: *const u16,
            dw_style: Dword,
            x: i32,
            y: i32,
            n_width: i32,
            n_height: i32,
            h_wnd_parent: Hwnd,
            h_menu: Hmenu,
            h_instance: Hinstance,
            lp_param: *mut c_void,
        ) -> Hwnd;
        fn ShowWindow(h_wnd: Hwnd, n_cmd_show: i32) -> Bool;
        fn UpdateWindow(h_wnd: Hwnd) -> Bool;
        fn DestroyWindow(h_wnd: Hwnd) -> Bool;
        fn DefWindowProcW(h_wnd: Hwnd, msg: Uint, w_param: Wparam, l_param: Lparam) -> Lresult;
        fn PeekMessageW(
            lp_msg: *mut Msg,
            h_wnd: Hwnd,
            w_msg_filter_min: Uint,
            w_msg_filter_max: Uint,
            w_remove_msg: Uint,
        ) -> Bool;
        fn TranslateMessage(lp_msg: *const Msg) -> Bool;
        fn DispatchMessageW(lp_msg: *const Msg) -> Lresult;
        fn SetWindowLongW(h_wnd: Hwnd, n_index: i32, dw_new_long: i32) -> i32;
        fn SetWindowPos(
            h_wnd: Hwnd,
            h_wnd_insert_after: Hwnd,
            x: i32,
            y: i32,
            cx: i32,
            cy: i32,
            u_flags: Uint,
        ) -> Bool;
        fn GetSystemMetrics(n_index: i32) -> i32;
        fn GetDC(h_wnd: Hwnd) -> Hdc;
        fn ReleaseDC(h_wnd: Hwnd, h_dc: Hdc) -> i32;
        fn PostQuitMessage(n_exit_code: i32);
    }

    fn to_wide_null(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    unsafe extern "system" fn wnd_proc(
        hwnd: Hwnd,
        msg: Uint,
        w_param: Wparam,
        l_param: Lparam,
    ) -> Lresult {
        match msg {
            WM_CLOSE => {
                unsafe {
                    PostQuitMessage(0);
                }
                0
            }
            WM_DESTROY => 0,
            _ => unsafe { DefWindowProcW(hwnd, msg, w_param, l_param) },
        }
    }

    static CLASS_REGISTERED: OnceLock<Result<Vec<u16>, String>> = OnceLock::new();

    fn ensure_window_class(hinstance: Hinstance) -> Result<&'static [u16], String> {
        let res = CLASS_REGISTERED.get_or_init(|| {
            let class_name = to_wide_null("HeliosGpuSuiteWindowClass");
            let wc = WndClassW {
                style: CS_OWNDC | CS_HREDRAW | CS_VREDRAW,
                lpfn_wnd_proc: wnd_proc,
                cb_cls_extra: 0,
                cb_wnd_extra: 0,
                h_instance: hinstance,
                h_icon: ptr::null_mut(),
                h_cursor: unsafe { LoadCursorW(ptr::null_mut(), IDC_ARROW) },
                hbr_background: ptr::null_mut(),
                lpsz_menu_name: ptr::null(),
                lpsz_class_name: class_name.as_ptr(),
            };
            let atom = unsafe { RegisterClassW(&wc) };
            if atom == 0 {
                let err = unsafe { GetLastError() };
                // ERROR_CLASS_ALREADY_EXISTS = 1410
                if err != 1410 {
                    return Err(format!("RegisterClassW failed (GetLastError={err})"));
                }
            }
            Ok(class_name)
        });
        match res {
            Ok(v) => Ok(v.as_slice()),
            Err(e) => Err(e.clone()),
        }
    }

    pub struct TestWindow {
        hwnd: Hwnd,
        hinstance: Hinstance,
        hdc: Hdc,
        width: u32,
        height: u32,
        fullscreen: bool,
    }

    impl TestWindow {
        pub fn new(title: &str, width: u32, height: u32, fullscreen: bool) -> Result<Self, String> {
            let w = width.max(64);
            let h = height.max(64);
            let hinstance = unsafe { GetModuleHandleW(ptr::null()) };
            let class_name = ensure_window_class(hinstance)?;
            let title_w = to_wide_null(title);

            let (style, ex_style, win_x, win_y, win_w, win_h) = if fullscreen {
                let sw = unsafe { GetSystemMetrics(SM_CXSCREEN) };
                let sh = unsafe { GetSystemMetrics(SM_CYSCREEN) };
                let fw = if sw > 0 { sw } else { w as i32 };
                let fh = if sh > 0 { sh } else { h as i32 };
                (WS_POPUP | WS_VISIBLE, WS_EX_APPWINDOW, 0, 0, fw, fh)
            } else {
                let style = WS_OVERLAPPEDWINDOW | WS_VISIBLE;
                let mut rc = Rect {
                    left: 0,
                    top: 0,
                    right: w as i32,
                    bottom: h as i32,
                };
                unsafe {
                    AdjustWindowRectEx(&mut rc, style, 0, WS_EX_APPWINDOW);
                }
                (
                    style,
                    WS_EX_APPWINDOW,
                    32,
                    32,
                    rc.right - rc.left,
                    rc.bottom - rc.top,
                )
            };

            let hwnd = unsafe {
                CreateWindowExW(
                    ex_style,
                    class_name.as_ptr(),
                    title_w.as_ptr(),
                    style,
                    win_x,
                    win_y,
                    win_w,
                    win_h,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    hinstance,
                    ptr::null_mut(),
                )
            };
            if hwnd.is_null() {
                let err = unsafe { GetLastError() };
                return Err(format!("CreateWindowExW failed (GetLastError={err})"));
            }

            unsafe {
                ShowWindow(hwnd, SW_SHOW);
                UpdateWindow(hwnd);
            }
            let hdc = unsafe { GetDC(hwnd) };
            if hdc.is_null() {
                unsafe {
                    DestroyWindow(hwnd);
                }
                return Err("GetDC returned null".to_string());
            }

            let mut win = Self {
                hwnd,
                hinstance,
                hdc,
                width: w,
                height: h,
                fullscreen,
            };
            win.pump_messages();
            Ok(win)
        }

        #[inline]
        pub fn hwnd(&self) -> *mut c_void {
            self.hwnd
        }

        #[inline]
        pub fn hinstance(&self) -> *mut c_void {
            self.hinstance
        }

        #[inline]
        pub fn hdc(&self) -> *mut c_void {
            self.hdc
        }

        #[inline]
        pub fn width(&self) -> u32 {
            self.width
        }

        #[inline]
        pub fn height(&self) -> u32 {
            self.height
        }

        #[inline]
        pub fn is_fullscreen(&self) -> bool {
            self.fullscreen
        }

        /// Drain pending Win32 messages. Returns `false` if a quit message was received.
        pub fn pump_messages(&mut self) -> bool {
            let mut msg = Msg {
                hwnd: ptr::null_mut(),
                message: 0,
                w_param: 0,
                l_param: 0,
                time: 0,
                pt: Point { x: 0, y: 0 },
                l_private: 0,
            };
            let mut alive = true;
            unsafe {
                while PeekMessageW(&mut msg, ptr::null_mut(), 0, 0, PM_REMOVE) != 0 {
                    if msg.message == WM_QUIT {
                        alive = false;
                    }
                    TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            }
            alive
        }

        /// Resize the client area to `width x height`.
        pub fn resize(&mut self, width: u32, height: u32) -> Result<(), String> {
            let w = width.max(64);
            let h = height.max(64);
            let (win_w, win_h) = if self.fullscreen {
                (w as i32, h as i32)
            } else {
                let mut rc = Rect {
                    left: 0,
                    top: 0,
                    right: w as i32,
                    bottom: h as i32,
                };
                unsafe {
                    AdjustWindowRectEx(&mut rc, WS_OVERLAPPEDWINDOW | WS_VISIBLE, 0, WS_EX_APPWINDOW);
                }
                (rc.right - rc.left, rc.bottom - rc.top)
            };
            let ok = unsafe {
                SetWindowPos(
                    self.hwnd,
                    ptr::null_mut(),
                    if self.fullscreen { 0 } else { 32 },
                    if self.fullscreen { 0 } else { 32 },
                    win_w,
                    win_h,
                    SWP_NOZORDER | SWP_NOACTIVATE | SWP_SHOWWINDOW | SWP_FRAMECHANGED,
                )
            };
            if ok == 0 {
                let err = unsafe { GetLastError() };
                return Err(format!("SetWindowPos resize failed (GetLastError={err})"));
            }
            self.width = w;
            self.height = h;
            self.pump_messages();
            Ok(())
        }

        /// Switch between borderless fullscreen and windowed mode.
        pub fn set_fullscreen(&mut self, fullscreen: bool) -> Result<(), String> {
            self.fullscreen = fullscreen;
            let style = if fullscreen {
                WS_POPUP | WS_VISIBLE
            } else {
                WS_OVERLAPPEDWINDOW | WS_VISIBLE
            };
            unsafe {
                SetWindowLongW(self.hwnd, GWL_STYLE, style as i32);
            }
            let (target_w, target_h) = if fullscreen {
                let sw = unsafe { GetSystemMetrics(SM_CXSCREEN) };
                let sh = unsafe { GetSystemMetrics(SM_CYSCREEN) };
                let fw = if sw > 0 { sw as u32 } else { self.width };
                let fh = if sh > 0 { sh as u32 } else { self.height };
                (fw, fh)
            } else {
                (self.width, self.height)
            };
            self.resize(target_w, target_h)
        }
    }

    impl Drop for TestWindow {
        fn drop(&mut self) {
            unsafe {
                if !self.hdc.is_null() {
                    ReleaseDC(self.hwnd, self.hdc);
                }
                if !self.hwnd.is_null() {
                    DestroyWindow(self.hwnd);
                }
            }
        }
    }
}

#[cfg(not(windows))]
mod platform {
    use std::ffi::c_void;
    use std::ptr;

    /// Non-Windows stub for `TestWindow`.
    pub struct TestWindow {
        width: u32,
        height: u32,
        fullscreen: bool,
    }

    impl TestWindow {
        pub fn new(_title: &str, _width: u32, _height: u32, _fullscreen: bool) -> Result<Self, String> {
            Err("Win32 TestWindow is only available on Windows".to_string())
        }

        #[inline]
        pub fn hwnd(&self) -> *mut c_void {
            ptr::null_mut()
        }

        #[inline]
        pub fn hinstance(&self) -> *mut c_void {
            ptr::null_mut()
        }

        #[inline]
        pub fn hdc(&self) -> *mut c_void {
            ptr::null_mut()
        }

        #[inline]
        pub fn width(&self) -> u32 {
            self.width
        }

        #[inline]
        pub fn height(&self) -> u32 {
            self.height
        }

        #[inline]
        pub fn is_fullscreen(&self) -> bool {
            self.fullscreen
        }

        pub fn pump_messages(&mut self) -> bool {
            true
        }

        pub fn resize(&mut self, width: u32, height: u32) -> Result<(), String> {
            self.width = width;
            self.height = height;
            Ok(())
        }

        pub fn set_fullscreen(&mut self, fullscreen: bool) -> Result<(), String> {
            self.fullscreen = fullscreen;
            Ok(())
        }
    }
}

pub use platform::TestWindow;

/// Helper to silence unused import warning when `c_void` is only referenced inside submodules.
#[allow(dead_code)]
fn _assert_window_ptr(_p: *mut c_void) {}

//! OpenGL / WGL GPU test backend (owned by @gl-backend).
//!
//! Pure Win32 `gdi32.dll` + `opengl32.dll` WGL FFI via `LoadLibraryA`/`LoadLibraryExA`/
//! `GetProcAddress`/`wglGetProcAddress` with zero external OpenGL crates.
//!
//! When Mesa Zink (`opengl32.dll` + `libgallium_wgl.dll`) is placed next to the executable,
//! sets `GALLIUM_DRIVER=zink` (if unset) before loading `opengl32.dll` and invokes Mesa's
//! exported `wglChoosePixelFormat`/`wglSetPixelFormat`/`wglSwapBuffers` directly so
//! `gdi32full.dll` cannot redirect calls back to `System32\opengl32.dll`.

use crate::backends::{run_case, CaseOutcome};
use crate::report::{SuiteConfig, TestResult};
use crate::watchdog::WatchdogHandle;

/// Parsed OpenGL `major.minor` version from `GL_VERSION`.
#[cfg_attr(not(windows), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct GlVersion {
    major: u32,
    minor: u32,
}

#[cfg_attr(not(windows), allow(dead_code))]
impl GlVersion {
    fn parse(version_str: &str) -> Self {
        let token = version_str.split_whitespace().next().unwrap_or("");
        let mut parts = token.split('.');
        let major = parts.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
        let minor = parts.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
        Self { major, minor }
    }

    fn at_least(self, major: u32, minor: u32) -> bool {
        (self.major, self.minor) >= (major, minor)
    }
}

/// Classification of the active OpenGL renderer string.
#[cfg_attr(not(windows), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RendererKind {
    /// Microsoft inbox `opengl32.dll` GDI Generic 1.1 software fallback.
    GdiGeneric,
    /// Mesa software rasterizer (`llvmpipe`, `softpipe`, `swrast`).
    MesaSoftware,
    /// Hardware-accelerated Zink / Helios / native GPU renderer.
    HardwareOrZink,
}

#[cfg_attr(not(windows), allow(dead_code))]
fn classify_renderer(renderer: &str) -> RendererKind {
    let lower = renderer.to_ascii_lowercase();
    if lower.contains("gdi generic") {
        RendererKind::GdiGeneric
    } else if lower.contains("llvmpipe")
        || lower.contains("softpipe")
        || lower.contains("swrast")
    {
        RendererKind::MesaSoftware
    } else {
        RendererKind::HardwareOrZink
    }
}

/// Run all OpenGL / WGL tests enabled by `cfg`.
pub fn run_tests(cfg: &SuiteConfig, wd: &WatchdogHandle) -> Vec<TestResult> {
    let mut results = Vec::new();

    #[cfg(windows)]
    {
        type CaseFn = fn(&SuiteConfig, &WatchdogHandle) -> CaseOutcome;
        let cases: &[(&str, CaseFn)] = &[
            ("gl_context_info", win::test_gl_context_info),
            ("gl_shaders_vbo_fbo_crc", win::test_gl_shaders_vbo_fbo_crc),
            ("gl_compute_ssbo", win::test_gl_compute_ssbo),
            (
                "gl_swapbuffers_present_stress",
                win::test_gl_swapbuffers_present_stress,
            ),
        ];
        for &(name, func) in cases {
            if let Some(res) = run_case("gl", name, cfg, wd, func) {
                results.push(res);
            }
        }
    }

    #[cfg(not(windows))]
    {
        let cases = [
            "gl_context_info",
            "gl_shaders_vbo_fbo_crc",
            "gl_compute_ssbo",
            "gl_swapbuffers_present_stress",
        ];
        for name in cases {
            if let Some(res) = run_case("gl", name, cfg, wd, |_cfg, _wd| {
                CaseOutcome::Skip("OpenGL/WGL backend is Windows-only".to_string())
            }) {
                results.push(res);
            }
        }
    }

    results
}

#[cfg(windows)]
mod win {
    use super::{classify_renderer, GlVersion, RendererKind};
    use crate::backends::CaseOutcome;
    use crate::crc::{crc32_u32, inspect_packed_frame, verify_frame_change};
    use crate::report::{compute_frame_stats, SuiteConfig, TestMetrics};
    use crate::watchdog::WatchdogHandle;
    use crate::win32_window::TestWindow;
    use std::ffi::{c_char, c_void, CStr, CString};
    use std::mem::{size_of, transmute};
    use std::ptr;
    use std::sync::OnceLock;
    use std::time::Instant;

    type Hmodule = *mut c_void;
    type Hdc = *mut c_void;
    type Hglrc = *mut c_void;
    type Bool = i32;
    type Dword = u32;
    type Farproc = *const c_void;

    type GLenum = u32;
    type GLboolean = u8;
    type GLbitfield = u32;
    type GLint = i32;
    type GLuint = u32;
    type GLsizei = i32;
    type GLfloat = f32;
    type GLsizeiptr = isize;
    type GLintptr = isize;

    const LOAD_WITH_ALTERED_SEARCH_PATH: Dword = 0x0000_0008;

    const PFD_DOUBLEBUFFER: u32 = 0x0000_0001;
    const PFD_DRAW_TO_WINDOW: u32 = 0x0000_0004;
    const PFD_SUPPORT_OPENGL: u32 = 0x0000_0020;
    const PFD_TYPE_RGBA: u8 = 0;
    const PFD_MAIN_PLANE: u8 = 0;

    const WGL_CONTEXT_MAJOR_VERSION_ARB: i32 = 0x2091;
    const WGL_CONTEXT_MINOR_VERSION_ARB: i32 = 0x2092;
    const WGL_CONTEXT_PROFILE_MASK_ARB: i32 = 0x9126;
    const WGL_CONTEXT_CORE_PROFILE_BIT_ARB: i32 = 0x0000_0001;
    const WGL_CONTEXT_COMPATIBILITY_PROFILE_BIT_ARB: i32 = 0x0000_0002;

    const GL_NO_ERROR: GLenum = 0;
    const GL_COLOR_BUFFER_BIT: GLbitfield = 0x0000_4000;
    const GL_TRIANGLES: GLenum = 0x0004;
    const GL_FALSE: GLboolean = 0;
    const GL_UNSIGNED_BYTE: GLenum = 0x1401;
    const GL_FLOAT: GLenum = 0x1406;
    const GL_RGBA: GLenum = 0x1908;
    const GL_RGBA8: GLint = 0x8058;
    const GL_VENDOR: GLenum = 0x1F00;
    const GL_RENDERER: GLenum = 0x1F01;
    const GL_VERSION: GLenum = 0x1F02;
    const GL_SHADING_LANGUAGE_VERSION: GLenum = 0x8B8C;
    const GL_PACK_ALIGNMENT: GLenum = 0x0D05;
    const GL_TEXTURE_2D: GLenum = 0x0DE1;
    const GL_TEXTURE_MAG_FILTER: GLenum = 0x2800;
    const GL_TEXTURE_MIN_FILTER: GLenum = 0x2801;
    const GL_NEAREST: GLint = 0x2600;
    const GL_ARRAY_BUFFER: GLenum = 0x8892;
    const GL_STATIC_DRAW: GLenum = 0x88E4;
    const GL_DYNAMIC_COPY: GLenum = 0x88EA;
    const GL_FRAGMENT_SHADER: GLenum = 0x8B30;
    const GL_VERTEX_SHADER: GLenum = 0x8B31;
    const GL_COMPILE_STATUS: GLenum = 0x8B81;
    const GL_LINK_STATUS: GLenum = 0x8B82;
    const GL_INFO_LOG_LENGTH: GLenum = 0x8B84;
    const GL_FRAMEBUFFER: GLenum = 0x8D40;
    const GL_COLOR_ATTACHMENT0: GLenum = 0x8CE0;
    const GL_FRAMEBUFFER_COMPLETE: GLenum = 0x8CD5;
    const GL_COMPUTE_SHADER: GLenum = 0x91B9;
    const GL_SHADER_STORAGE_BUFFER: GLenum = 0x90D2;
    const GL_SHADER_STORAGE_BARRIER_BIT: GLbitfield = 0x0000_2000;
    const GL_BUFFER_UPDATE_BARRIER_BIT: GLbitfield = 0x0000_0200;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct PixelFormatDescriptor {
        n_size: u16,
        n_version: u16,
        dw_flags: u32,
        i_pixel_type: u8,
        c_color_bits: u8,
        c_red_bits: u8,
        c_red_shift: u8,
        c_green_bits: u8,
        c_green_shift: u8,
        c_blue_bits: u8,
        c_blue_shift: u8,
        c_alpha_bits: u8,
        c_alpha_shift: u8,
        c_accum_bits: u8,
        c_accum_red_bits: u8,
        c_accum_green_bits: u8,
        c_accum_blue_bits: u8,
        c_accum_alpha_bits: u8,
        c_depth_bits: u8,
        c_stencil_bits: u8,
        c_aux_buffers: u8,
        i_layer_type: u8,
        b_reserved: u8,
        dw_layer_mask: u32,
        dw_visible_mask: u32,
        dw_damage_mask: u32,
    }

    const _: () = assert!(size_of::<PixelFormatDescriptor>() == 40);

    impl PixelFormatDescriptor {
        fn rgba32_double_buffered() -> Self {
            Self {
                n_size: size_of::<Self>() as u16,
                n_version: 1,
                dw_flags: PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER,
                i_pixel_type: PFD_TYPE_RGBA,
                c_color_bits: 32,
                c_red_bits: 0,
                c_red_shift: 0,
                c_green_bits: 0,
                c_green_shift: 0,
                c_blue_bits: 0,
                c_blue_shift: 0,
                c_alpha_bits: 8,
                c_alpha_shift: 0,
                c_accum_bits: 0,
                c_accum_red_bits: 0,
                c_accum_green_bits: 0,
                c_accum_blue_bits: 0,
                c_accum_alpha_bits: 0,
                c_depth_bits: 24,
                c_stencil_bits: 8,
                c_aux_buffers: 0,
                i_layer_type: PFD_MAIN_PLANE,
                b_reserved: 0,
                dw_layer_mask: 0,
                dw_visible_mask: 0,
                dw_damage_mask: 0,
            }
        }
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(lp_lib_file_name: *const c_char) -> Hmodule;
        fn LoadLibraryExA(
            lp_lib_file_name: *const c_char,
            h_file: *mut c_void,
            dw_flags: Dword,
        ) -> Hmodule;
        fn GetProcAddress(h_module: Hmodule, lp_proc_name: *const c_char) -> Farproc;
        fn GetModuleFileNameA(h_module: Hmodule, lp_filename: *mut c_char, n_size: Dword) -> Dword;
        fn SetEnvironmentVariableA(lp_name: *const c_char, lp_value: *const c_char) -> Bool;
        fn GetLastError() -> Dword;
    }

    type FnChoosePixelFormat =
        unsafe extern "system" fn(Hdc, *const PixelFormatDescriptor) -> i32;
    type FnSetPixelFormat =
        unsafe extern "system" fn(Hdc, i32, *const PixelFormatDescriptor) -> Bool;
    type FnSwapBuffers = unsafe extern "system" fn(Hdc) -> Bool;

    type FnWglCreateContext = unsafe extern "system" fn(Hdc) -> Hglrc;
    type FnWglDeleteContext = unsafe extern "system" fn(Hglrc) -> Bool;
    type FnWglMakeCurrent = unsafe extern "system" fn(Hdc, Hglrc) -> Bool;
    type FnWglGetProcAddress = unsafe extern "system" fn(*const c_char) -> Farproc;
    type FnWglCreateContextAttribsArb =
        unsafe extern "system" fn(Hdc, Hglrc, *const i32) -> Hglrc;
    type FnWglSwapIntervalExt = unsafe extern "system" fn(i32) -> Bool;

    // GL 1.1 core functions exported directly from opengl32.dll
    type FnGlGetString = unsafe extern "system" fn(GLenum) -> *const u8;
    type FnGlGetError = unsafe extern "system" fn() -> GLenum;
    type FnGlViewport = unsafe extern "system" fn(GLint, GLint, GLsizei, GLsizei);
    type FnGlClearColor = unsafe extern "system" fn(GLfloat, GLfloat, GLfloat, GLfloat);
    type FnGlClear = unsafe extern "system" fn(GLbitfield);
    type FnGlDrawArrays = unsafe extern "system" fn(GLenum, GLint, GLsizei);
    type FnGlPixelStorei = unsafe extern "system" fn(GLenum, GLint);
    type FnGlReadPixels =
        unsafe extern "system" fn(GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, *mut c_void);
    type FnGlFinish = unsafe extern "system" fn();
    type FnGlGenTextures = unsafe extern "system" fn(GLsizei, *mut GLuint);
    type FnGlDeleteTextures = unsafe extern "system" fn(GLsizei, *const GLuint);
    type FnGlBindTexture = unsafe extern "system" fn(GLenum, GLuint);
    type FnGlTexImage2D = unsafe extern "system" fn(
        GLenum,
        GLint,
        GLint,
        GLsizei,
        GLsizei,
        GLint,
        GLenum,
        GLenum,
        *const c_void,
    );
    type FnGlTexParameteri = unsafe extern "system" fn(GLenum, GLenum, GLint);
    type FnGlBegin = unsafe extern "system" fn(GLenum);
    type FnGlEnd = unsafe extern "system" fn();
    type FnGlColor3f = unsafe extern "system" fn(GLfloat, GLfloat, GLfloat);
    type FnGlVertex2f = unsafe extern "system" fn(GLfloat, GLfloat);

    // GL 2.0 / 3.0 / 3.3 functions loaded via wglGetProcAddress
    type FnGlCreateShader = unsafe extern "system" fn(GLenum) -> GLuint;
    type FnGlShaderSource =
        unsafe extern "system" fn(GLuint, GLsizei, *const *const c_char, *const GLint);
    type FnGlCompileShader = unsafe extern "system" fn(GLuint);
    type FnGlGetShaderiv = unsafe extern "system" fn(GLuint, GLenum, *mut GLint);
    type FnGlGetShaderInfoLog =
        unsafe extern "system" fn(GLuint, GLsizei, *mut GLsizei, *mut c_char);
    type FnGlDeleteShader = unsafe extern "system" fn(GLuint);
    type FnGlCreateProgram = unsafe extern "system" fn() -> GLuint;
    type FnGlAttachShader = unsafe extern "system" fn(GLuint, GLuint);
    type FnGlLinkProgram = unsafe extern "system" fn(GLuint);
    type FnGlGetProgramiv = unsafe extern "system" fn(GLuint, GLenum, *mut GLint);
    type FnGlGetProgramInfoLog =
        unsafe extern "system" fn(GLuint, GLsizei, *mut GLsizei, *mut c_char);
    type FnGlUseProgram = unsafe extern "system" fn(GLuint);
    type FnGlDeleteProgram = unsafe extern "system" fn(GLuint);
    type FnGlGetUniformLocation = unsafe extern "system" fn(GLuint, *const c_char) -> GLint;
    type FnGlUniform1f = unsafe extern "system" fn(GLint, GLfloat);
    type FnGlGenVertexArrays = unsafe extern "system" fn(GLsizei, *mut GLuint);
    type FnGlBindVertexArray = unsafe extern "system" fn(GLuint);
    type FnGlDeleteVertexArrays = unsafe extern "system" fn(GLsizei, *const GLuint);
    type FnGlGenBuffers = unsafe extern "system" fn(GLsizei, *mut GLuint);
    type FnGlBindBuffer = unsafe extern "system" fn(GLenum, GLuint);
    type FnGlBufferData =
        unsafe extern "system" fn(GLenum, GLsizeiptr, *const c_void, GLenum);
    type FnGlDeleteBuffers = unsafe extern "system" fn(GLsizei, *const GLuint);
    type FnGlEnableVertexAttribArray = unsafe extern "system" fn(GLuint);
    type FnGlVertexAttribPointer = unsafe extern "system" fn(
        GLuint,
        GLint,
        GLenum,
        GLboolean,
        GLsizei,
        *const c_void,
    );
    type FnGlGenFramebuffers = unsafe extern "system" fn(GLsizei, *mut GLuint);
    type FnGlBindFramebuffer = unsafe extern "system" fn(GLenum, GLuint);
    type FnGlFramebufferTexture2D =
        unsafe extern "system" fn(GLenum, GLenum, GLenum, GLuint, GLint);
    type FnGlCheckFramebufferStatus = unsafe extern "system" fn(GLenum) -> GLenum;
    type FnGlDeleteFramebuffers = unsafe extern "system" fn(GLsizei, *const GLuint);
    type FnGlReadBuffer = unsafe extern "system" fn(GLenum);

    // GL 4.3 compute / SSBO functions
    type FnGlBindBufferBase = unsafe extern "system" fn(GLenum, GLuint, GLuint);
    type FnGlDispatchCompute = unsafe extern "system" fn(GLuint, GLuint, GLuint);
    type FnGlMemoryBarrier = unsafe extern "system" fn(GLbitfield);
    type FnGlGetBufferSubData =
        unsafe extern "system" fn(GLenum, GLintptr, GLsizeiptr, *mut c_void);

    /// Process-wide loaded `gdi32.dll` + `opengl32.dll` WGL handles (intentionally kept loaded
    /// for the process lifetime to avoid Mesa DLL unload/reload hazards).
    struct WglLib {
        opengl32_addr: usize,
        dll_path: String,
        is_mesa_standalone: bool,
        choose_pixel_format: FnChoosePixelFormat,
        set_pixel_format: FnSetPixelFormat,
        swap_buffers: FnSwapBuffers,
        wgl_create_context: FnWglCreateContext,
        wgl_delete_context: FnWglDeleteContext,
        wgl_make_current: FnWglMakeCurrent,
        wgl_get_proc_address: FnWglGetProcAddress,
        gl_get_string: FnGlGetString,
        gl_get_error: FnGlGetError,
        gl_viewport: FnGlViewport,
        gl_clear_color: FnGlClearColor,
        gl_clear: FnGlClear,
        gl_draw_arrays: FnGlDrawArrays,
        gl_pixel_storei: FnGlPixelStorei,
        gl_read_pixels: FnGlReadPixels,
        gl_finish: FnGlFinish,
        gl_gen_textures: FnGlGenTextures,
        gl_delete_textures: FnGlDeleteTextures,
        gl_bind_texture: FnGlBindTexture,
        gl_tex_image_2d: FnGlTexImage2D,
        gl_tex_parameteri: FnGlTexParameteri,
        gl_read_buffer: Option<FnGlReadBuffer>,
        gl_begin: Option<FnGlBegin>,
        gl_end: Option<FnGlEnd>,
        gl_color3f: Option<FnGlColor3f>,
        gl_vertex2f: Option<FnGlVertex2f>,
    }

    // SAFETY: Process-wide DLL handles and immutable function pointers are safe to share across threads.
    unsafe impl Send for WglLib {}
    unsafe impl Sync for WglLib {}

    static WGL_LIB: OnceLock<Result<WglLib, String>> = OnceLock::new();

    fn set_env_if_unset(name: &str, value: &str) {
        if std::env::var_os(name).is_none() {
            if let (Ok(k), Ok(v)) = (CString::new(name), CString::new(value)) {
                unsafe {
                    SetEnvironmentVariableA(k.as_ptr(), v.as_ptr());
                }
            }
        }
    }

    fn get_module_path(hmod: Hmodule) -> String {
        let mut buf = [0u8; 512];
        let len = unsafe {
            GetModuleFileNameA(hmod, buf.as_mut_ptr() as *mut c_char, buf.len() as Dword)
        } as usize;
        if len == 0 {
            return "<unknown>".to_string();
        }
        String::from_utf8_lossy(&buf[..len.min(buf.len())]).into_owned()
    }

    unsafe fn load_sym<T>(hmod: Hmodule, name: &str) -> Result<T, String> {
        let cname = CString::new(name).map_err(|_| format!("invalid symbol name {name}"))?;
        let ptr = unsafe { GetProcAddress(hmod, cname.as_ptr()) };
        if ptr.is_null() {
            return Err(format!("GetProcAddress({name}) returned null"));
        }
        Ok(unsafe { std::mem::transmute_copy::<Farproc, T>(&ptr) })
    }

    unsafe fn try_load_sym<T>(hmod: Hmodule, name: &str) -> Option<T> {
        let cname = CString::new(name).ok()?;
        let ptr = unsafe { GetProcAddress(hmod, cname.as_ptr()) };
        if ptr.is_null() {
            None
        } else {
            Some(unsafe { std::mem::transmute_copy::<Farproc, T>(&ptr) })
        }
    }

    fn is_valid_wgl_proc(p: Farproc) -> bool {
        let addr = p as usize;
        addr != 0 && addr != 1 && addr != 2 && addr != 3 && addr != usize::MAX
    }

    impl WglLib {
        fn get() -> Result<&'static Self, String> {
            let res = WGL_LIB.get_or_init(Self::load);
            match res {
                Ok(lib) => Ok(lib),
                Err(e) => Err(e.clone()),
            }
        }

        fn load() -> Result<Self, String> {
            // Ensure Mesa's libgallium_wgl.dll picks Zink over llvmpipe when loaded side-by-side.
            set_env_if_unset("GALLIUM_DRIVER", "zink");
            set_env_if_unset("MESA_LOADER_DRIVER_OVERRIDE", "zink");
            set_env_if_unset("ZINK_DESCRIPTORS", "lazy");

            let gdi_name = c"gdi32.dll";
            let gdi32 = unsafe { LoadLibraryA(gdi_name.as_ptr()) };
            if gdi32.is_null() {
                let err = unsafe { GetLastError() };
                return Err(format!("LoadLibraryA(gdi32.dll) failed (err={err})"));
            }

            // Prefer an opengl32.dll placed alongside our executable (Mesa Zink bundle) with
            // LOAD_WITH_ALTERED_SEARCH_PATH so libgallium_wgl.dll in the same directory resolves
            // even if the caller's working directory differs.
            let mut opengl32: Hmodule = ptr::null_mut();
            if let Ok(exe) = std::env::current_exe() {
                if let Some(dir) = exe.parent() {
                    let local_gl = dir.join("opengl32.dll");
                    if local_gl.is_file() {
                        if let Ok(cpath) = CString::new(local_gl.to_string_lossy().as_bytes()) {
                            opengl32 = unsafe {
                                LoadLibraryExA(
                                    cpath.as_ptr(),
                                    ptr::null_mut(),
                                    LOAD_WITH_ALTERED_SEARCH_PATH,
                                )
                            };
                        }
                    }
                }
            }
            if opengl32.is_null() {
                let gl_name = c"opengl32.dll";
                opengl32 = unsafe { LoadLibraryA(gl_name.as_ptr()) };
            }
            if opengl32.is_null() {
                let err = unsafe { GetLastError() };
                return Err(format!("LoadLibraryA(opengl32.dll) failed (err={err})"));
            }

            let dll_path = get_module_path(opengl32);
            // Mesa standalone opengl32.dll exports DrvSwapBuffers; inbox System32\opengl32.dll does not.
            let is_mesa_standalone =
                unsafe { !GetProcAddress(opengl32, c"DrvSwapBuffers".as_ptr()).is_null() };

            // On Mesa standalone opengl32.dll, call wglChoosePixelFormat/wglSetPixelFormat/
            // wglSwapBuffers directly on our loaded opengl32.dll so gdi32full.dll cannot route
            // pixel format / swap calls to System32\opengl32.dll.
            let (choose_pixel_format, set_pixel_format, swap_buffers) = if is_mesa_standalone {
                let c = unsafe {
                    load_sym::<FnChoosePixelFormat>(opengl32, "wglChoosePixelFormat")
                        .or_else(|_| load_sym(gdi32, "ChoosePixelFormat"))?
                };
                let s = unsafe {
                    load_sym::<FnSetPixelFormat>(opengl32, "wglSetPixelFormat")
                        .or_else(|_| load_sym(gdi32, "SetPixelFormat"))?
                };
                let sw = unsafe {
                    load_sym::<FnSwapBuffers>(opengl32, "wglSwapBuffers")
                        .or_else(|_| load_sym(gdi32, "SwapBuffers"))?
                };
                (c, s, sw)
            } else {
                let c = unsafe { load_sym::<FnChoosePixelFormat>(gdi32, "ChoosePixelFormat")? };
                let s = unsafe { load_sym::<FnSetPixelFormat>(gdi32, "SetPixelFormat")? };
                let sw = unsafe { load_sym::<FnSwapBuffers>(gdi32, "SwapBuffers")? };
                (c, s, sw)
            };

            Ok(Self {
                opengl32_addr: opengl32 as usize,
                dll_path,
                is_mesa_standalone,
                choose_pixel_format,
                set_pixel_format,
                swap_buffers,
                wgl_create_context: unsafe { load_sym(opengl32, "wglCreateContext")? },
                wgl_delete_context: unsafe { load_sym(opengl32, "wglDeleteContext")? },
                wgl_make_current: unsafe { load_sym(opengl32, "wglMakeCurrent")? },
                wgl_get_proc_address: unsafe { load_sym(opengl32, "wglGetProcAddress")? },
                gl_get_string: unsafe { load_sym(opengl32, "glGetString")? },
                gl_get_error: unsafe { load_sym(opengl32, "glGetError")? },
                gl_viewport: unsafe { load_sym(opengl32, "glViewport")? },
                gl_clear_color: unsafe { load_sym(opengl32, "glClearColor")? },
                gl_clear: unsafe { load_sym(opengl32, "glClear")? },
                gl_draw_arrays: unsafe { load_sym(opengl32, "glDrawArrays")? },
                gl_pixel_storei: unsafe { load_sym(opengl32, "glPixelStorei")? },
                gl_read_pixels: unsafe { load_sym(opengl32, "glReadPixels")? },
                gl_finish: unsafe { load_sym(opengl32, "glFinish")? },
                gl_gen_textures: unsafe { load_sym(opengl32, "glGenTextures")? },
                gl_delete_textures: unsafe { load_sym(opengl32, "glDeleteTextures")? },
                gl_bind_texture: unsafe { load_sym(opengl32, "glBindTexture")? },
                gl_tex_image_2d: unsafe { load_sym(opengl32, "glTexImage2D")? },
                gl_tex_parameteri: unsafe { load_sym(opengl32, "glTexParameteri")? },
                gl_read_buffer: unsafe { try_load_sym(opengl32, "glReadBuffer") },
                gl_begin: unsafe { try_load_sym(opengl32, "glBegin") },
                gl_end: unsafe { try_load_sym(opengl32, "glEnd") },
                gl_color3f: unsafe { try_load_sym(opengl32, "glColor3f") },
                gl_vertex2f: unsafe { try_load_sym(opengl32, "glVertex2f") },
            })
        }

        fn opengl32(&self) -> Hmodule {
            self.opengl32_addr as Hmodule
        }

        /// Resolve an OpenGL or WGL extension function pointer (requires a current WGL context).
        fn get_proc_raw(&self, name: &str) -> Option<Farproc> {
            let cname = CString::new(name).ok()?;
            let p = unsafe { (self.wgl_get_proc_address)(cname.as_ptr()) };
            if is_valid_wgl_proc(p) {
                return Some(p);
            }
            let p2 = unsafe { GetProcAddress(self.opengl32(), cname.as_ptr()) };
            if !p2.is_null() {
                Some(p2)
            } else {
                None
            }
        }

        unsafe fn get_proc<T>(&self, name: &str) -> Result<T, String> {
            let p = self
                .get_proc_raw(name)
                .ok_or_else(|| format!("missing OpenGL entry point: {name}"))?;
            Ok(unsafe { std::mem::transmute_copy::<Farproc, T>(&p) })
        }

        fn query_gl_string(&self, name: GLenum) -> String {
            let ptr = unsafe { (self.gl_get_string)(name) };
            if ptr.is_null() {
                String::new()
            } else {
                unsafe { CStr::from_ptr(ptr as *const c_char) }
                    .to_string_lossy()
                    .into_owned()
            }
        }

        fn drain_gl_errors(&self) -> Option<GLenum> {
            let mut first = None;
            for _ in 0..16 {
                let err = unsafe { (self.gl_get_error)() };
                if err == GL_NO_ERROR {
                    break;
                }
                if first.is_none() {
                    first = Some(err);
                }
            }
            first
        }
    }

    /// Active WGL context bound to a `TestWindow` HDC, with automatic cleanup on `Drop`.
    struct GlContext {
        wgl: &'static WglLib,
        win: TestWindow,
        hglrc: Hglrc,
        vendor: String,
        renderer: String,
        version_str: String,
        glsl_version: String,
        version: GlVersion,
        profile: &'static str,
        swap_interval_ext: Option<FnWglSwapIntervalExt>,
    }

    impl GlContext {
        fn create(
            title: &str,
            width: u32,
            height: u32,
            fullscreen: bool,
            wd: &WatchdogHandle,
        ) -> Result<Self, String> {
            wd.beat("load_wgl", 0);
            let wgl = WglLib::get()?;

            wd.beat("create_window", 0);
            let win = TestWindow::new(title, width, height, fullscreen)?;
            let hdc = win.hdc();

            wd.beat("set_pixel_format", 0);
            let pfd = PixelFormatDescriptor::rgba32_double_buffered();
            let pf = unsafe { (wgl.choose_pixel_format)(hdc, &pfd) };
            if pf == 0 {
                let err = unsafe { GetLastError() };
                return Err(format!(
                    "ChoosePixelFormat failed (err={err}, dll={})",
                    wgl.dll_path
                ));
            }
            let set_ok = unsafe { (wgl.set_pixel_format)(hdc, pf, &pfd) };
            if set_ok == 0 {
                let err = unsafe { GetLastError() };
                return Err(format!(
                    "SetPixelFormat(pf={pf}) failed (err={err}, dll={})",
                    wgl.dll_path
                ));
            }

            wd.beat("create_legacy_context", 0);
            let legacy_ctx = unsafe { (wgl.wgl_create_context)(hdc) };
            if legacy_ctx.is_null() {
                let err = unsafe { GetLastError() };
                return Err(format!(
                    "wglCreateContext failed (err={err}, dll={})",
                    wgl.dll_path
                ));
            }
            if unsafe { (wgl.wgl_make_current)(hdc, legacy_ctx) } == 0 {
                let err = unsafe { GetLastError() };
                unsafe {
                    (wgl.wgl_delete_context)(legacy_ctx);
                }
                return Err(format!("wglMakeCurrent(legacy) failed (err={err})"));
            }

            // Attempt upgrade to OpenGL 4.6 / 4.3 / 3.3 Core Profile via wglCreateContextAttribsARB.
            wd.beat("upgrade_core_context", 0);
            let mut active_ctx = legacy_ctx;
            let mut profile = "legacy";

            if let Some(raw_fn) = wgl.get_proc_raw("wglCreateContextAttribsARB") {
                let create_attribs: FnWglCreateContextAttribsArb = unsafe { transmute(raw_fn) };
                let candidates: &[(i32, i32, i32, &str)] = &[
                    (4, 6, WGL_CONTEXT_CORE_PROFILE_BIT_ARB, "core-4.6"),
                    (4, 5, WGL_CONTEXT_CORE_PROFILE_BIT_ARB, "core-4.5"),
                    (4, 3, WGL_CONTEXT_CORE_PROFILE_BIT_ARB, "core-4.3"),
                    (3, 3, WGL_CONTEXT_CORE_PROFILE_BIT_ARB, "core-3.3"),
                    (4, 6, WGL_CONTEXT_COMPATIBILITY_PROFILE_BIT_ARB, "compat-4.6"),
                    (3, 3, WGL_CONTEXT_COMPATIBILITY_PROFILE_BIT_ARB, "compat-3.3"),
                ];
                for &(maj, min, mask, label) in candidates {
                    let attribs = [
                        WGL_CONTEXT_MAJOR_VERSION_ARB,
                        maj,
                        WGL_CONTEXT_MINOR_VERSION_ARB,
                        min,
                        WGL_CONTEXT_PROFILE_MASK_ARB,
                        mask,
                        0,
                    ];
                    let upgraded =
                        unsafe { create_attribs(hdc, ptr::null_mut(), attribs.as_ptr()) };
                    if !upgraded.is_null() {
                        if unsafe { (wgl.wgl_make_current)(hdc, upgraded) } != 0 {
                            unsafe {
                                (wgl.wgl_delete_context)(legacy_ctx);
                            }
                            active_ctx = upgraded;
                            profile = label;
                            break;
                        } else {
                            unsafe {
                                (wgl.wgl_delete_context)(upgraded);
                            }
                        }
                    }
                }
            }

            wd.beat("query_gl_strings", 0);
            let vendor = wgl.query_gl_string(GL_VENDOR);
            let renderer = wgl.query_gl_string(GL_RENDERER);
            let version_str = wgl.query_gl_string(GL_VERSION);
            let version = GlVersion::parse(&version_str);
            let glsl_version = if version.at_least(2, 0) {
                wgl.query_gl_string(GL_SHADING_LANGUAGE_VERSION)
            } else {
                String::new()
            };
            // Drain any benign error from querying GL_SHADING_LANGUAGE_VERSION on old contexts.
            let _ = wgl.drain_gl_errors();

            let swap_interval_ext = wgl
                .get_proc_raw("wglSwapIntervalEXT")
                .map(|p| unsafe { transmute::<Farproc, FnWglSwapIntervalExt>(p) });

            Ok(Self {
                wgl,
                win,
                hglrc: active_ctx,
                vendor,
                renderer,
                version_str,
                glsl_version,
                version,
                profile,
                swap_interval_ext,
            })
        }

        fn swap_buffers(&self) -> Result<(), String> {
            let ok = unsafe { (self.wgl.swap_buffers)(self.win.hdc()) };
            if ok == 0 {
                let err = unsafe { GetLastError() };
                Err(format!("SwapBuffers failed (err={err})"))
            } else {
                Ok(())
            }
        }
    }

    impl Drop for GlContext {
        fn drop(&mut self) {
            unsafe {
                (self.wgl.wgl_make_current)(ptr::null_mut(), ptr::null_mut());
                if !self.hglrc.is_null() {
                    (self.wgl.wgl_delete_context)(self.hglrc);
                    self.hglrc = ptr::null_mut();
                }
            }
        }
    }

    /// Loaded GL 3.3 shader + VAO/VBO + FBO entry points.
    struct Gl33Procs {
        create_shader: FnGlCreateShader,
        shader_source: FnGlShaderSource,
        compile_shader: FnGlCompileShader,
        get_shaderiv: FnGlGetShaderiv,
        get_shader_info_log: FnGlGetShaderInfoLog,
        delete_shader: FnGlDeleteShader,
        create_program: FnGlCreateProgram,
        attach_shader: FnGlAttachShader,
        link_program: FnGlLinkProgram,
        get_programiv: FnGlGetProgramiv,
        get_program_info_log: FnGlGetProgramInfoLog,
        use_program: FnGlUseProgram,
        delete_program: FnGlDeleteProgram,
        get_uniform_location: FnGlGetUniformLocation,
        uniform1f: FnGlUniform1f,
        gen_vertex_arrays: FnGlGenVertexArrays,
        bind_vertex_array: FnGlBindVertexArray,
        delete_vertex_arrays: FnGlDeleteVertexArrays,
        gen_buffers: FnGlGenBuffers,
        bind_buffer: FnGlBindBuffer,
        buffer_data: FnGlBufferData,
        delete_buffers: FnGlDeleteBuffers,
        enable_vertex_attrib_array: FnGlEnableVertexAttribArray,
        vertex_attrib_pointer: FnGlVertexAttribPointer,
        gen_framebuffers: FnGlGenFramebuffers,
        bind_framebuffer: FnGlBindFramebuffer,
        framebuffer_texture_2d: FnGlFramebufferTexture2D,
        check_framebuffer_status: FnGlCheckFramebufferStatus,
        delete_framebuffers: FnGlDeleteFramebuffers,
    }

    impl Gl33Procs {
        fn load(wgl: &WglLib) -> Result<Self, String> {
            unsafe {
                Ok(Self {
                    create_shader: wgl.get_proc("glCreateShader")?,
                    shader_source: wgl.get_proc("glShaderSource")?,
                    compile_shader: wgl.get_proc("glCompileShader")?,
                    get_shaderiv: wgl.get_proc("glGetShaderiv")?,
                    get_shader_info_log: wgl.get_proc("glGetShaderInfoLog")?,
                    delete_shader: wgl.get_proc("glDeleteShader")?,
                    create_program: wgl.get_proc("glCreateProgram")?,
                    attach_shader: wgl.get_proc("glAttachShader")?,
                    link_program: wgl.get_proc("glLinkProgram")?,
                    get_programiv: wgl.get_proc("glGetProgramiv")?,
                    get_program_info_log: wgl.get_proc("glGetProgramInfoLog")?,
                    use_program: wgl.get_proc("glUseProgram")?,
                    delete_program: wgl.get_proc("glDeleteProgram")?,
                    get_uniform_location: wgl.get_proc("glGetUniformLocation")?,
                    uniform1f: wgl.get_proc("glUniform1f")?,
                    gen_vertex_arrays: wgl.get_proc("glGenVertexArrays")?,
                    bind_vertex_array: wgl.get_proc("glBindVertexArray")?,
                    delete_vertex_arrays: wgl.get_proc("glDeleteVertexArrays")?,
                    gen_buffers: wgl.get_proc("glGenBuffers")?,
                    bind_buffer: wgl.get_proc("glBindBuffer")?,
                    buffer_data: wgl.get_proc("glBufferData")?,
                    delete_buffers: wgl.get_proc("glDeleteBuffers")?,
                    enable_vertex_attrib_array: wgl.get_proc("glEnableVertexAttribArray")?,
                    vertex_attrib_pointer: wgl.get_proc("glVertexAttribPointer")?,
                    gen_framebuffers: wgl.get_proc("glGenFramebuffers")?,
                    bind_framebuffer: wgl.get_proc("glBindFramebuffer")?,
                    framebuffer_texture_2d: wgl.get_proc("glFramebufferTexture2D")?,
                    check_framebuffer_status: wgl.get_proc("glCheckFramebufferStatus")?,
                    delete_framebuffers: wgl.get_proc("glDeleteFramebuffers")?,
                })
            }
        }

        fn compile_shader(&self, kind: GLenum, source: &str) -> Result<GLuint, String> {
            let shader = unsafe { (self.create_shader)(kind) };
            if shader == 0 {
                return Err(format!("glCreateShader(0x{kind:X}) returned 0"));
            }
            let csrc = CString::new(source).map_err(|_| "shader source contains NUL".to_string())?;
            let ptr = csrc.as_ptr();
            let len = source.len() as GLint;
            unsafe {
                (self.shader_source)(shader, 1, &ptr, &len);
                (self.compile_shader)(shader);
            }
            let mut status: GLint = 0;
            unsafe {
                (self.get_shaderiv)(shader, GL_COMPILE_STATUS, &mut status);
            }
            if status == 0 {
                let mut log_len: GLint = 0;
                unsafe {
                    (self.get_shaderiv)(shader, GL_INFO_LOG_LENGTH, &mut log_len);
                }
                let mut buf = vec![0u8; (log_len.max(1) as usize).min(4096)];
                let mut written: GLsizei = 0;
                unsafe {
                    (self.get_shader_info_log)(
                        shader,
                        buf.len() as GLsizei,
                        &mut written,
                        buf.as_mut_ptr() as *mut c_char,
                    );
                    (self.delete_shader)(shader);
                }
                let log = String::from_utf8_lossy(&buf[..written.max(0) as usize]);
                return Err(format!("shader compile failed: {}", log.trim()));
            }
            Ok(shader)
        }

        fn link_program(&self, shaders: &[GLuint]) -> Result<GLuint, String> {
            let prog = unsafe { (self.create_program)() };
            if prog == 0 {
                return Err("glCreateProgram returned 0".to_string());
            }
            for &s in shaders {
                unsafe {
                    (self.attach_shader)(prog, s);
                }
            }
            unsafe {
                (self.link_program)(prog);
            }
            let mut status: GLint = 0;
            unsafe {
                (self.get_programiv)(prog, GL_LINK_STATUS, &mut status);
            }
            if status == 0 {
                let mut log_len: GLint = 0;
                unsafe {
                    (self.get_programiv)(prog, GL_INFO_LOG_LENGTH, &mut log_len);
                }
                let mut buf = vec![0u8; (log_len.max(1) as usize).min(4096)];
                let mut written: GLsizei = 0;
                unsafe {
                    (self.get_program_info_log)(
                        prog,
                        buf.len() as GLsizei,
                        &mut written,
                        buf.as_mut_ptr() as *mut c_char,
                    );
                    (self.delete_program)(prog);
                }
                let log = String::from_utf8_lossy(&buf[..written.max(0) as usize]);
                return Err(format!("program link failed: {}", log.trim()));
            }
            Ok(prog)
        }
    }

    const TRI_VS_330: &str = r#"#version 330 core
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec3 aColor;
uniform float uPhase;
out vec3 vColor;
void main() {
    float c = cos(uPhase);
    float s = sin(uPhase);
    vec2 p = vec2(aPos.x * c - aPos.y * s, aPos.x * s + aPos.y * c);
    gl_Position = vec4(p, 0.0, 1.0);
    vColor = clamp(aColor * (0.65 + 0.35 * sin(uPhase + aPos.x * 2.0)), 0.05, 1.0);
}
"#;

    const TRI_FS_330: &str = r#"#version 330 core
in vec3 vColor;
out vec4 FragColor;
void main() {
    FragColor = vec4(vColor, 1.0);
}
"#;

    const COMPUTE_430: &str = r#"#version 430 core
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer DataBuf {
    uint data[];
};
void main() {
    uint idx = gl_GlobalInvocationID.x;
    data[idx] = data[idx] * 3u + 7u;
}
"#;

    /// Interleaved `(x, y, r, g, b)` vertices for a large RGB triangle.
    const TRI_VERTICES: [f32; 15] = [
        -0.80, -0.70, 1.0, 0.15, 0.10, // bottom-left
        0.80, -0.70, 0.10, 1.0, 0.25, // bottom-right
        0.00, 0.85, 0.15, 0.30, 1.0, // top
    ];

    /// Helper: draw an animated frame using GL 1.1 fixed-function fallback.
    fn draw_gl11_frame(wgl: &WglLib, w: u32, h: u32, phase: f32) {
        let r = 0.20 + 0.30 * phase.sin().abs();
        let g = 0.20 + 0.30 * (phase + 1.5).sin().abs();
        let b = 0.25 + 0.35 * (phase + 3.0).sin().abs();
        unsafe {
            (wgl.gl_viewport)(0, 0, w as GLsizei, h as GLsizei);
            (wgl.gl_clear_color)(r, g, b, 1.0);
            (wgl.gl_clear)(GL_COLOR_BUFFER_BIT);
            if let (Some(begin), Some(end), Some(color3f), Some(vertex2f)) =
                (wgl.gl_begin, wgl.gl_end, wgl.gl_color3f, wgl.gl_vertex2f)
            {
                let c = phase.cos();
                let s = phase.sin();
                begin(GL_TRIANGLES);
                color3f(1.0, 0.2, 0.1);
                vertex2f(-0.75 * c + 0.65 * s, -0.75 * s - 0.65 * c);
                color3f(0.1, 1.0, 0.2);
                vertex2f(0.75 * c + 0.65 * s, 0.75 * s - 0.65 * c);
                color3f(0.2, 0.3, 1.0);
                vertex2f(-0.80 * s, 0.80 * c);
                end();
            }
        }
    }

    // -------------------------------------------------------------------------
    // Test 1: gl_context_info
    // -------------------------------------------------------------------------
    pub fn test_gl_context_info(_cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
        let ctx = match GlContext::create("Helios GL Context Probe", 256, 256, false, wd) {
            Ok(c) => c,
            Err(e) => {
                return CaseOutcome::Fail {
                    error: e,
                    metrics: TestMetrics::default(),
                };
            }
        };

        let kind = classify_renderer(&ctx.renderer);
        let summary = format!(
            "GL {}.{} ({}) | renderer={} | vendor={} | glsl={} | dll={} (mesa_wgl={})",
            ctx.version.major,
            ctx.version.minor,
            ctx.profile,
            ctx.renderer,
            ctx.vendor,
            if ctx.glsl_version.is_empty() {
                "n/a"
            } else {
                &ctx.glsl_version
            },
            ctx.wgl.dll_path,
            ctx.wgl.is_mesa_standalone,
        );

        let metrics = TestMetrics {
            notes: summary,
            ..Default::default()
        };

        match kind {
            RendererKind::GdiGeneric => CaseOutcome::Fail {
                error: format!(
                    "Microsoft GDI Generic software fallback active (GL {}); Zink opengl32.dll is NOT active (loaded: {})",
                    ctx.version_str, ctx.wgl.dll_path
                ),
                metrics,
            },
            RendererKind::MesaSoftware => CaseOutcome::Fail {
                error: format!(
                    "Mesa software rasterizer '{}' active instead of Zink/Helios (check GALLIUM_DRIVER=zink and vulkan-1.dll)",
                    ctx.renderer
                ),
                metrics,
            },
            RendererKind::HardwareOrZink => {
                if !ctx.version.at_least(3, 3) {
                    CaseOutcome::Fail {
                        error: format!(
                            "OpenGL version {}.{} < 3.3 on renderer '{}'",
                            ctx.version.major, ctx.version.minor, ctx.renderer
                        ),
                        metrics,
                    }
                } else {
                    CaseOutcome::Pass(metrics)
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Test 2: gl_shaders_vbo_fbo_crc
    // -------------------------------------------------------------------------
    pub fn test_gl_shaders_vbo_fbo_crc(_cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
        let fbo_w: u32 = 512;
        let fbo_h: u32 = 512;
        let ctx = match GlContext::create("Helios GL Shaders+FBO", fbo_w, fbo_h, false, wd) {
            Ok(c) => c,
            Err(e) => {
                return CaseOutcome::Fail {
                    error: e,
                    metrics: TestMetrics::default(),
                };
            }
        };

        if !ctx.version.at_least(3, 3) {
            // GL 1.1 fallback path: fixed-function clear + triangle + glReadPixels CRC check.
            wd.beat("gl11_fallback_render", 0);
            let mut buf0 = vec![0u8; (fbo_w * fbo_h * 4) as usize];
            let mut buf1 = vec![0u8; (fbo_w * fbo_h * 4) as usize];

            unsafe {
                (ctx.wgl.gl_pixel_storei)(GL_PACK_ALIGNMENT, 1);
            }
            draw_gl11_frame(ctx.wgl, fbo_w, fbo_h, 0.2);
            unsafe {
                (ctx.wgl.gl_finish)();
                (ctx.wgl.gl_read_pixels)(
                    0,
                    0,
                    fbo_w as GLsizei,
                    fbo_h as GLsizei,
                    GL_RGBA,
                    GL_UNSIGNED_BYTE,
                    buf0.as_mut_ptr() as *mut c_void,
                );
            }
            wd.beat("gl11_fallback_render", 1);
            draw_gl11_frame(ctx.wgl, fbo_w, fbo_h, 1.4);
            unsafe {
                (ctx.wgl.gl_finish)();
                (ctx.wgl.gl_read_pixels)(
                    0,
                    0,
                    fbo_w as GLsizei,
                    fbo_h as GLsizei,
                    GL_RGBA,
                    GL_UNSIGNED_BYTE,
                    buf1.as_mut_ptr() as *mut c_void,
                );
            }

            let c0 = inspect_packed_frame(&buf0, fbo_w, fbo_h);
            let c1 = inspect_packed_frame(&buf1, fbo_w, fbo_h);
            let metrics = TestMetrics {
                frames: 2,
                crc32: Some(c1.crc32),
                unique_frames: if c0.crc32 != c1.crc32 { 2 } else { 1 },
                notes: format!(
                    "GL 1.1 fallback ({}) crc0=0x{:08X} crc1=0x{:08X}",
                    ctx.renderer, c0.crc32, c1.crc32
                ),
                ..Default::default()
            };
            return match verify_frame_change(&c0, &c1, false) {
                Ok(()) => CaseOutcome::Pass(metrics),
                Err(e) => CaseOutcome::Fail {
                    error: format!("GL 1.1 fallback readback check failed: {e}"),
                    metrics,
                },
            };
        }

        // GL >= 3.3 Core Profile path: VS+FS #version 330 core + VAO/VBO + FBO + glReadPixels
        wd.beat("load_gl33_procs", 0);
        let gl = match Gl33Procs::load(ctx.wgl) {
            Ok(p) => p,
            Err(e) => {
                return CaseOutcome::Fail {
                    error: e,
                    metrics: TestMetrics::default(),
                };
            }
        };

        wd.beat("compile_shaders", 0);
        let vs = match gl.compile_shader(GL_VERTEX_SHADER, TRI_VS_330) {
            Ok(s) => s,
            Err(e) => {
                return CaseOutcome::Fail {
                    error: format!("vertex {e}"),
                    metrics: TestMetrics::default(),
                };
            }
        };
        let fs = match gl.compile_shader(GL_FRAGMENT_SHADER, TRI_FS_330) {
            Ok(s) => s,
            Err(e) => {
                unsafe {
                    (gl.delete_shader)(vs);
                }
                return CaseOutcome::Fail {
                    error: format!("fragment {e}"),
                    metrics: TestMetrics::default(),
                };
            }
        };
        let prog = match gl.link_program(&[vs, fs]) {
            Ok(p) => {
                unsafe {
                    (gl.delete_shader)(vs);
                    (gl.delete_shader)(fs);
                }
                p
            }
            Err(e) => {
                unsafe {
                    (gl.delete_shader)(vs);
                    (gl.delete_shader)(fs);
                }
                return CaseOutcome::Fail {
                    error: e,
                    metrics: TestMetrics::default(),
                };
            }
        };

        wd.beat("setup_vao_vbo_fbo", 0);
        let mut vao: GLuint = 0;
        let mut vbo: GLuint = 0;
        let mut fbo: GLuint = 0;
        let mut tex: GLuint = 0;
        unsafe {
            (gl.gen_vertex_arrays)(1, &mut vao);
            (gl.bind_vertex_array)(vao);
            (gl.gen_buffers)(1, &mut vbo);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
            (gl.buffer_data)(
                GL_ARRAY_BUFFER,
                size_of::<[f32; 15]>() as GLsizeiptr,
                TRI_VERTICES.as_ptr() as *const c_void,
                GL_STATIC_DRAW,
            );
            let stride = (5 * size_of::<f32>()) as GLsizei;
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, stride, ptr::null());
            (gl.enable_vertex_attrib_array)(1);
            (gl.vertex_attrib_pointer)(
                1,
                3,
                GL_FLOAT,
                GL_FALSE,
                stride,
                (2 * size_of::<f32>()) as *const c_void,
            );

            (ctx.wgl.gl_gen_textures)(1, &mut tex);
            (ctx.wgl.gl_bind_texture)(GL_TEXTURE_2D, tex);
            (ctx.wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            (ctx.wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            (ctx.wgl.gl_tex_image_2d)(
                GL_TEXTURE_2D,
                0,
                GL_RGBA8,
                fbo_w as GLsizei,
                fbo_h as GLsizei,
                0,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                ptr::null(),
            );

            (gl.gen_framebuffers)(1, &mut fbo);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (gl.framebuffer_texture_2d)(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
            if let Some(read_buf) = ctx.wgl.gl_read_buffer {
                read_buf(GL_COLOR_ATTACHMENT0);
            }
        }

        let fb_status = unsafe { (gl.check_framebuffer_status)(GL_FRAMEBUFFER) };
        if fb_status != GL_FRAMEBUFFER_COMPLETE {
            unsafe {
                (gl.bind_framebuffer)(GL_FRAMEBUFFER, 0);
                (gl.delete_framebuffers)(1, &fbo);
                (ctx.wgl.gl_delete_textures)(1, &tex);
                (gl.delete_buffers)(1, &vbo);
                (gl.delete_vertex_arrays)(1, &vao);
                (gl.delete_program)(prog);
            }
            return CaseOutcome::Fail {
                error: format!("FBO incomplete (status=0x{fb_status:04X})"),
                metrics: TestMetrics::default(),
            };
        }

        let phase_loc = unsafe { (gl.get_uniform_location)(prog, c"uPhase".as_ptr()) };
        unsafe {
            (ctx.wgl.gl_pixel_storei)(GL_PACK_ALIGNMENT, 1);
            (ctx.wgl.gl_viewport)(0, 0, fbo_w as GLsizei, fbo_h as GLsizei);
            (gl.use_program)(prog);
            (gl.bind_vertex_array)(vao);
        }

        let render_and_read = |frame_idx: u64, phase: f32, bg: [f32; 3]| -> Vec<u8> {
            wd.beat("render_fbo", frame_idx);
            unsafe {
                (ctx.wgl.gl_clear_color)(bg[0], bg[1], bg[2], 1.0);
                (ctx.wgl.gl_clear)(GL_COLOR_BUFFER_BIT);
                if phase_loc >= 0 {
                    (gl.uniform1f)(phase_loc, phase);
                }
                (ctx.wgl.gl_draw_arrays)(GL_TRIANGLES, 0, 3);
                (ctx.wgl.gl_finish)();
            }
            wd.beat("readback_fbo", frame_idx);
            let mut pixels = vec![0u8; (fbo_w * fbo_h * 4) as usize];
            unsafe {
                (ctx.wgl.gl_read_pixels)(
                    0,
                    0,
                    fbo_w as GLsizei,
                    fbo_h as GLsizei,
                    GL_RGBA,
                    GL_UNSIGNED_BYTE,
                    pixels.as_mut_ptr() as *mut c_void,
                );
            }
            pixels
        };

        let buf0 = render_and_read(0, 0.15, [0.08, 0.12, 0.22]);
        let buf1 = render_and_read(1, 1.35, [0.22, 0.09, 0.14]);
        let gl_err = ctx.wgl.drain_gl_errors();

        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, 0);
            (gl.bind_vertex_array)(0);
            (gl.use_program)(0);
            (gl.delete_framebuffers)(1, &fbo);
            (ctx.wgl.gl_delete_textures)(1, &tex);
            (gl.delete_buffers)(1, &vbo);
            (gl.delete_vertex_arrays)(1, &vao);
            (gl.delete_program)(prog);
        }

        wd.beat("verify_crc", 2);
        let c0 = inspect_packed_frame(&buf0, fbo_w, fbo_h);
        let c1 = inspect_packed_frame(&buf1, fbo_w, fbo_h);

        let metrics = TestMetrics {
            frames: 2,
            crc32: Some(c1.crc32),
            unique_frames: if c0.crc32 != c1.crc32 { 2 } else { 1 },
            notes: format!(
                "GL {}.{} FBO {}x{} crc0=0x{:08X} crc1=0x{:08X} | {}",
                ctx.version.major, ctx.version.minor, fbo_w, fbo_h, c0.crc32, c1.crc32, ctx.renderer
            ),
            ..Default::default()
        };

        if let Some(err_code) = gl_err {
            return CaseOutcome::Fail {
                error: format!("OpenGL error during shader/FBO render: 0x{err_code:04X}"),
                metrics,
            };
        }

        match verify_frame_change(&c0, &c1, true) {
            Ok(()) => CaseOutcome::Pass(metrics),
            Err(e) => CaseOutcome::Fail { error: e, metrics },
        }
    }

    // -------------------------------------------------------------------------
    // Test 3: gl_compute_ssbo
    // -------------------------------------------------------------------------
    pub fn test_gl_compute_ssbo(_cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
        let ctx = match GlContext::create("Helios GL Compute SSBO", 256, 256, false, wd) {
            Ok(c) => c,
            Err(e) => {
                return CaseOutcome::Fail {
                    error: e,
                    metrics: TestMetrics::default(),
                };
            }
        };

        if !ctx.version.at_least(4, 3) {
            return CaseOutcome::Skip(format!(
                "requires GL >= 4.3 (active: GL {}.{} / {})",
                ctx.version.major, ctx.version.minor, ctx.renderer
            ));
        }

        wd.beat("load_gl43_procs", 0);
        let gl = match Gl33Procs::load(ctx.wgl) {
            Ok(p) => p,
            Err(e) => return CaseOutcome::Skip(format!("requires GL >= 4.3 ({e})")),
        };
        let (bind_buffer_base, dispatch_compute, memory_barrier, get_buffer_sub_data) = match (
            unsafe { ctx.wgl.get_proc::<FnGlBindBufferBase>("glBindBufferBase") },
            unsafe { ctx.wgl.get_proc::<FnGlDispatchCompute>("glDispatchCompute") },
            unsafe { ctx.wgl.get_proc::<FnGlMemoryBarrier>("glMemoryBarrier") },
            unsafe { ctx.wgl.get_proc::<FnGlGetBufferSubData>("glGetBufferSubData") },
        ) {
            (Ok(a), Ok(b), Ok(c), Ok(d)) => (a, b, c, d),
            _ => {
                return CaseOutcome::Skip(format!(
                    "requires GL >= 4.3 (glDispatchCompute/SSBO entry points unavailable on {})",
                    ctx.renderer
                ));
            }
        };

        wd.beat("compile_compute", 0);
        let cs = match gl.compile_shader(GL_COMPUTE_SHADER, COMPUTE_430) {
            Ok(s) => s,
            Err(e) => {
                return CaseOutcome::Fail {
                    error: format!("compute {e}"),
                    metrics: TestMetrics::default(),
                };
            }
        };
        let prog = match gl.link_program(&[cs]) {
            Ok(p) => {
                unsafe {
                    (gl.delete_shader)(cs);
                }
                p
            }
            Err(e) => {
                unsafe {
                    (gl.delete_shader)(cs);
                }
                return CaseOutcome::Fail {
                    error: e,
                    metrics: TestMetrics::default(),
                };
            }
        };

        const ELEMS: usize = 65_536;
        let input: Vec<u32> = (0..ELEMS as u32)
            .map(|i| i.wrapping_mul(17).wrapping_add(5))
            .collect();
        let expected: Vec<u32> = input
            .iter()
            .map(|&v| v.wrapping_mul(3).wrapping_add(7))
            .collect();
        let byte_len = (ELEMS * size_of::<u32>()) as GLsizeiptr;

        wd.beat("upload_ssbo", 0);
        let mut ssbo: GLuint = 0;
        unsafe {
            (gl.gen_buffers)(1, &mut ssbo);
            (gl.bind_buffer)(GL_SHADER_STORAGE_BUFFER, ssbo);
            (gl.buffer_data)(
                GL_SHADER_STORAGE_BUFFER,
                byte_len,
                input.as_ptr() as *const c_void,
                GL_DYNAMIC_COPY,
            );
            bind_buffer_base(GL_SHADER_STORAGE_BUFFER, 0, ssbo);
        }

        wd.beat("dispatch_compute", 0);
        unsafe {
            (gl.use_program)(prog);
            dispatch_compute((ELEMS / 64) as GLuint, 1, 1);
            memory_barrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
            (ctx.wgl.gl_finish)();
        }

        wd.beat("readback_ssbo", 0);
        let mut output = vec![0u32; ELEMS];
        unsafe {
            (gl.bind_buffer)(GL_SHADER_STORAGE_BUFFER, ssbo);
            get_buffer_sub_data(
                GL_SHADER_STORAGE_BUFFER,
                0,
                byte_len,
                output.as_mut_ptr() as *mut c_void,
            );
        }
        let gl_err = ctx.wgl.drain_gl_errors();

        unsafe {
            (gl.use_program)(0);
            (gl.bind_buffer)(GL_SHADER_STORAGE_BUFFER, 0);
            (gl.delete_buffers)(1, &ssbo);
            (gl.delete_program)(prog);
        }

        wd.beat("verify_ssbo", 1);
        let expected_crc = crc32_u32(&expected);
        let actual_crc = crc32_u32(&output);
        let metrics = TestMetrics {
            frames: 1,
            crc32: Some(actual_crc),
            unique_frames: 1,
            notes: format!(
                "SSBO {} u32 (expected=0x{:08X}, actual=0x{:08X}) | {}",
                ELEMS, expected_crc, actual_crc, ctx.renderer
            ),
            ..Default::default()
        };

        if let Some(err_code) = gl_err {
            return CaseOutcome::Fail {
                error: format!("OpenGL error during compute SSBO: 0x{err_code:04X}"),
                metrics,
            };
        }

        if let Some((idx, (&got, &want))) = output
            .iter()
            .zip(expected.iter())
            .enumerate()
            .find(|(_, (g, w))| g != w)
        {
            return CaseOutcome::Fail {
                error: format!(
                    "SSBO mismatch at index {idx}: got={got} expected={want} (crc=0x{actual_crc:08X} vs 0x{expected_crc:08X})"
                ),
                metrics,
            };
        }

        CaseOutcome::Pass(metrics)
    }

    // -------------------------------------------------------------------------
    // Test 4: gl_swapbuffers_present_stress
    // -------------------------------------------------------------------------
    pub fn test_gl_swapbuffers_present_stress(
        cfg: &SuiteConfig,
        wd: &WatchdogHandle,
    ) -> CaseOutcome {
        let target_frames = cfg.effective_frames(500);
        let mut ctx = match GlContext::create(
            "Helios GPU Suite - OpenGL Present Stress",
            cfg.width,
            cfg.height,
            cfg.fullscreen,
            wd,
        ) {
            Ok(c) => c,
            Err(e) => {
                return CaseOutcome::Fail {
                    error: e,
                    metrics: TestMetrics::default(),
                };
            }
        };

        // Disable VSync when wglSwapIntervalEXT is available so we measure true throughput.
        let vsync_off = if let Some(set_interval) = ctx.swap_interval_ext {
            unsafe { set_interval(0) != 0 }
        } else {
            false
        };

        let use_core_33 = ctx.version.at_least(3, 3);
        let mut gl33_state: Option<(Gl33Procs, GLuint, GLuint, GLuint, GLint)> = None;

        if use_core_33 {
            wd.beat("setup_present_pipeline", 0);
            if let Ok(gl) = Gl33Procs::load(ctx.wgl) {
                if let (Ok(vs), Ok(fs)) = (
                    gl.compile_shader(GL_VERTEX_SHADER, TRI_VS_330),
                    gl.compile_shader(GL_FRAGMENT_SHADER, TRI_FS_330),
                ) {
                    let prog_res = gl.link_program(&[vs, fs]);
                    unsafe {
                        (gl.delete_shader)(vs);
                        (gl.delete_shader)(fs);
                    }
                    if let Ok(prog) = prog_res {
                        let mut vao: GLuint = 0;
                        let mut vbo: GLuint = 0;
                        unsafe {
                            (gl.gen_vertex_arrays)(1, &mut vao);
                            (gl.bind_vertex_array)(vao);
                            (gl.gen_buffers)(1, &mut vbo);
                            (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
                            (gl.buffer_data)(
                                GL_ARRAY_BUFFER,
                                size_of::<[f32; 15]>() as GLsizeiptr,
                                TRI_VERTICES.as_ptr() as *const c_void,
                                GL_STATIC_DRAW,
                            );
                            let stride = (5 * size_of::<f32>()) as GLsizei;
                            (gl.enable_vertex_attrib_array)(0);
                            (gl.vertex_attrib_pointer)(
                                0,
                                2,
                                GL_FLOAT,
                                GL_FALSE,
                                stride,
                                ptr::null(),
                            );
                            (gl.enable_vertex_attrib_array)(1);
                            (gl.vertex_attrib_pointer)(
                                1,
                                3,
                                GL_FLOAT,
                                GL_FALSE,
                                stride,
                                (2 * size_of::<f32>()) as *const c_void,
                            );
                        }
                        let phase_loc =
                            unsafe { (gl.get_uniform_location)(prog, c"uPhase".as_ptr()) };
                        gl33_state = Some((gl, prog, vao, vbo, phase_loc));
                    }
                }
            }
        }

        let mut frame_times_ms = Vec::with_capacity(target_frames as usize);
        let mut present_error: Option<String> = None;

        for frame_idx in 0..target_frames {
            if !ctx.win.pump_messages() {
                break;
            }
            let frame_start = Instant::now();
            let phase = (frame_idx as f32) * 0.045;
            let r = 0.12 + 0.25 * phase.sin().abs();
            let g = 0.12 + 0.25 * (phase + 2.09).sin().abs();
            let b = 0.16 + 0.25 * (phase + 4.18).sin().abs();

            wd.beat("draw_frame", frame_idx as u64);
            let w = ctx.win.width();
            let h = ctx.win.height();
            if let Some((ref gl, prog, vao, _vbo, phase_loc)) = gl33_state {
                unsafe {
                    (ctx.wgl.gl_viewport)(0, 0, w as GLsizei, h as GLsizei);
                    (ctx.wgl.gl_clear_color)(r, g, b, 1.0);
                    (ctx.wgl.gl_clear)(GL_COLOR_BUFFER_BIT);
                    (gl.use_program)(prog);
                    if phase_loc >= 0 {
                        (gl.uniform1f)(phase_loc, phase);
                    }
                    (gl.bind_vertex_array)(vao);
                    (ctx.wgl.gl_draw_arrays)(GL_TRIANGLES, 0, 3);
                }
            } else {
                draw_gl11_frame(ctx.wgl, w, h, phase);
            }

            wd.beat("swap_buffers", frame_idx as u64);
            if let Err(e) = ctx.swap_buffers() {
                present_error = Some(format!("frame {frame_idx}: {e}"));
                break;
            }

            let dt_ms = frame_start.elapsed().as_secs_f64() * 1000.0;
            frame_times_ms.push(dt_ms);
        }

        wd.beat("finish_present", frame_times_ms.len() as u64);
        unsafe {
            (ctx.wgl.gl_finish)();
        }
        let gl_err = ctx.wgl.drain_gl_errors();

        if let Some((gl, prog, vao, vbo, _)) = gl33_state {
            unsafe {
                (gl.bind_vertex_array)(0);
                (gl.use_program)(0);
                (gl.delete_buffers)(1, &vbo);
                (gl.delete_vertex_arrays)(1, &vao);
                (gl.delete_program)(prog);
            }
        }

        let (fps, p50_ms, p99_ms) = compute_frame_stats(&frame_times_ms);
        let mode_label = if use_core_33 { "GL33" } else { "GL11-fallback" };
        let metrics = TestMetrics {
            frames: frame_times_ms.len() as u64,
            fps,
            p50_ms,
            p99_ms,
            unique_frames: frame_times_ms.len() as u32,
            notes: format!(
                "{} {}x{} vsync_off={} | GL {}.{} | {}",
                mode_label,
                ctx.win.width(),
                ctx.win.height(),
                vsync_off,
                ctx.version.major,
                ctx.version.minor,
                ctx.renderer
            ),
            ..Default::default()
        };

        if let Some(err) = present_error {
            return CaseOutcome::Fail {
                error: err,
                metrics,
            };
        }
        if let Some(err_code) = gl_err {
            return CaseOutcome::Fail {
                error: format!("OpenGL error during SwapBuffers stress: 0x{err_code:04X}"),
                metrics,
            };
        }
        if frame_times_ms.is_empty() {
            return CaseOutcome::Fail {
                error: "zero frames presented".to_string(),
                metrics,
            };
        }

        CaseOutcome::Pass(metrics)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_gl_version_strings() {
        assert_eq!(
            GlVersion::parse("4.6 (Core Profile) Mesa 26.3.2 (git-fe31263565)"),
            GlVersion { major: 4, minor: 6 }
        );
        assert_eq!(GlVersion::parse("1.1.0"), GlVersion { major: 1, minor: 1 });
        assert_eq!(GlVersion::parse("3.3.0 NVIDIA 570.12"), GlVersion { major: 3, minor: 3 });
        assert!(GlVersion::parse("4.6 Mesa").at_least(4, 3));
        assert!(!GlVersion::parse("3.3 Mesa").at_least(4, 3));
        assert!(!GlVersion::parse("1.1.0").at_least(3, 3));
    }

    #[test]
    fn classifies_renderers_accurately() {
        assert_eq!(classify_renderer("GDI Generic"), RendererKind::GdiGeneric);
        assert_eq!(
            classify_renderer("llvmpipe (LLVM 19.1.0, 256 bits)"),
            RendererKind::MesaSoftware
        );
        assert_eq!(
            classify_renderer("zink Vulkan 1.3(Infinibay Helios (NVIDIA RTX A5000))"),
            RendererKind::HardwareOrZink
        );
    }
}

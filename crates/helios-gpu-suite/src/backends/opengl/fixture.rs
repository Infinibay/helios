//! Shared OpenGL 4.6 (Windows WGL / Linux EGL + optional X11) fixture, loader,
//! constants, and GPU helper primitives.
//!
//! - On Windows: pure Win32 `gdi32.dll` + `opengl32.dll` WGL FFI via `LoadLibraryA`/
//!   `LoadLibraryExA`/`GetProcAddress`/`wglGetProcAddress` with Mesa Zink standalone DLL support.
//! - On Linux: dynamic `libEGL.so.1` (+ `libGL.so.1` fallback + optional `libX11.so.6` for
//!   windowed WSI tests) loaded via `libloading` with zero compile-time X11/EGL link deps.

#![cfg(any(windows, target_os = "linux"))]
#![allow(dead_code)]

use super::{GlVersion, RendererKind};
use crate::backends::CaseOutcome;
use crate::watchdog::WatchdogHandle;
#[cfg(windows)]
use crate::win32_window::TestWindow;
use bytemuck::Pod;
use std::ffi::{c_char, c_void, CStr, CString};
use std::mem::size_of;
#[cfg(windows)]
use std::mem::transmute;
use std::ptr;
use std::sync::OnceLock;

#[cfg(windows)]
pub type Hmodule = *mut c_void;
#[cfg(windows)]
pub type Hdc = *mut c_void;
#[cfg(windows)]
pub type Hglrc = *mut c_void;
#[cfg(windows)]
pub type Bool = i32;
#[cfg(windows)]
pub type Dword = u32;
pub type Farproc = *const c_void;

pub type GLenum = u32;
pub type GLboolean = u8;
pub type GLbitfield = u32;
pub type GLint = i32;
pub type GLuint = u32;
pub type GLsizei = i32;
pub type GLfloat = f32;
pub type GLdouble = f64;
pub type GLsizeiptr = isize;
pub type GLintptr = isize;
pub type GLuint64 = u64;
pub type GLsync = *mut c_void;

#[cfg(windows)]
const LOAD_WITH_ALTERED_SEARCH_PATH: Dword = 0x0000_0008;

#[cfg(windows)]
const PFD_DOUBLEBUFFER: u32 = 0x0000_0001;
#[cfg(windows)]
const PFD_DRAW_TO_WINDOW: u32 = 0x0000_0004;
#[cfg(windows)]
const PFD_SUPPORT_OPENGL: u32 = 0x0000_0020;
#[cfg(windows)]
const PFD_TYPE_RGBA: u8 = 0;
#[cfg(windows)]
const PFD_MAIN_PLANE: u8 = 0;

#[cfg(windows)]
const WGL_CONTEXT_MAJOR_VERSION_ARB: i32 = 0x2091;
#[cfg(windows)]
const WGL_CONTEXT_MINOR_VERSION_ARB: i32 = 0x2092;
#[cfg(windows)]
const WGL_CONTEXT_PROFILE_MASK_ARB: i32 = 0x9126;
#[cfg(windows)]
const WGL_CONTEXT_CORE_PROFILE_BIT_ARB: i32 = 0x0000_0001;
#[cfg(windows)]
const WGL_CONTEXT_COMPATIBILITY_PROFILE_BIT_ARB: i32 = 0x0000_0002;

// ---------------------------------------------------------------------------
// OpenGL 4.6 Core Constants (verified against Khronos glcorearb.h)
// ---------------------------------------------------------------------------
pub const GL_NO_ERROR: GLenum = 0;
pub const GL_FALSE: GLboolean = 0;
pub const GL_TRUE: GLboolean = 1;
pub const GL_NONE: GLenum = 0;

pub const GL_POINTS: GLenum = 0x0000;
pub const GL_LINES: GLenum = 0x0001;
pub const GL_TRIANGLES: GLenum = 0x0004;
pub const GL_TRIANGLE_STRIP: GLenum = 0x0005;
pub const GL_PATCHES: GLenum = 0x000E;

pub const GL_DEPTH_BUFFER_BIT: GLbitfield = 0x0000_0100;
pub const GL_STENCIL_BUFFER_BIT: GLbitfield = 0x0000_0400;
pub const GL_COLOR_BUFFER_BIT: GLbitfield = 0x0000_4000;

pub const GL_NEVER: GLenum = 0x0200;
pub const GL_LESS: GLenum = 0x0201;
pub const GL_EQUAL: GLenum = 0x0202;
pub const GL_LEQUAL: GLenum = 0x0203;
pub const GL_GREATER: GLenum = 0x0204;
pub const GL_NOTEQUAL: GLenum = 0x0205;
pub const GL_GEQUAL: GLenum = 0x0206;
pub const GL_ALWAYS: GLenum = 0x0207;

pub const GL_ZERO: GLenum = 0;
pub const GL_ONE: GLenum = 1;
pub const GL_SRC_ALPHA: GLenum = 0x0302;
pub const GL_ONE_MINUS_SRC_ALPHA: GLenum = 0x0303;
pub const GL_SRC1_COLOR: GLenum = 0x88F9;
pub const GL_ONE_MINUS_SRC1_COLOR: GLenum = 0x88FA;
pub const GL_FUNC_ADD: GLenum = 0x8006;
pub const GL_MIN: GLenum = 0x8007;
pub const GL_MAX: GLenum = 0x8008;
pub const GL_FUNC_SUBTRACT: GLenum = 0x800A;
pub const GL_FUNC_REVERSE_SUBTRACT: GLenum = 0x800B;

pub const GL_FRONT: GLenum = 0x0404;
pub const GL_BACK: GLenum = 0x0405;
pub const GL_FRONT_AND_BACK: GLenum = 0x0408;
pub const GL_CW: GLenum = 0x0900;
pub const GL_CCW: GLenum = 0x0901;
pub const GL_LINE: GLenum = 0x1B01;
pub const GL_FILL: GLenum = 0x1B02;

pub const GL_CULL_FACE: GLenum = 0x0B44;
pub const GL_DEPTH_TEST: GLenum = 0x0B71;
pub const GL_STENCIL_TEST: GLenum = 0x0B90;
pub const GL_BLEND: GLenum = 0x0BE2;
pub const GL_COLOR_LOGIC_OP: GLenum = 0x0BF2;
pub const GL_SCISSOR_TEST: GLenum = 0x0C11;
pub const GL_CLIP_DISTANCE0: GLenum = 0x3000;
pub const GL_POLYGON_OFFSET_FILL: GLenum = 0x8037;
pub const GL_MULTISAMPLE: GLenum = 0x809D;
pub const GL_SAMPLE_ALPHA_TO_COVERAGE: GLenum = 0x809E;
pub const GL_DEPTH_CLAMP: GLenum = 0x864F;
pub const GL_FRAMEBUFFER_SRGB: GLenum = 0x8DB9;
pub const GL_RASTERIZER_DISCARD: GLenum = 0x8C89;

pub const GL_COPY: GLenum = 0x1503;
pub const GL_XOR: GLenum = 0x1506;
pub const GL_FIRST_VERTEX_CONVENTION: GLenum = 0x8E4D;
pub const GL_LAST_VERTEX_CONVENTION: GLenum = 0x8E4E;
pub const GL_LOWER_LEFT: GLenum = 0x8CA1;
pub const GL_UPPER_LEFT: GLenum = 0x8CA2;
pub const GL_NEGATIVE_ONE_TO_ONE: GLenum = 0x935E;
pub const GL_ZERO_TO_ONE: GLenum = 0x935F;
pub const GL_PATCH_VERTICES: GLenum = 0x8E72;

pub const GL_UNPACK_ROW_LENGTH: GLenum = 0x0CF2;
pub const GL_UNPACK_SKIP_ROWS: GLenum = 0x0CF3;
pub const GL_UNPACK_SKIP_PIXELS: GLenum = 0x0CF4;
pub const GL_UNPACK_ALIGNMENT: GLenum = 0x0CF5;
pub const GL_PACK_ROW_LENGTH: GLenum = 0x0D02;
pub const GL_PACK_SKIP_ROWS: GLenum = 0x0D03;
pub const GL_PACK_SKIP_PIXELS: GLenum = 0x0D04;
pub const GL_PACK_ALIGNMENT: GLenum = 0x0D05;

pub const GL_MAX_TEXTURE_SIZE: GLenum = 0x0D33;
pub const GL_MAX_DRAW_BUFFERS: GLenum = 0x8824;
pub const GL_MAX_COLOR_ATTACHMENTS: GLenum = 0x8CDF;
pub const GL_MAX_SAMPLES: GLenum = 0x8D57;
pub const GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT: GLenum = 0x8A34;
pub const GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS: GLenum = 0x90EB;

pub const GL_BYTE: GLenum = 0x1400;
pub const GL_UNSIGNED_BYTE: GLenum = 0x1401;
pub const GL_SHORT: GLenum = 0x1402;
pub const GL_UNSIGNED_SHORT: GLenum = 0x1403;
pub const GL_INT: GLenum = 0x1404;
pub const GL_UNSIGNED_INT: GLenum = 0x1405;
pub const GL_FLOAT: GLenum = 0x1406;
pub const GL_UNSIGNED_INT_2_10_10_10_REV: GLenum = 0x8368;
pub const GL_UNSIGNED_INT_24_8: GLenum = 0x84FA;
pub const GL_FLOAT_32_UNSIGNED_INT_24_8_REV: GLenum = 0x8DAD;

pub const GL_INVERT: GLenum = 0x150A;
pub const GL_KEEP: GLenum = 0x1E00;
pub const GL_REPLACE: GLenum = 0x1E01;
pub const GL_INCR: GLenum = 0x1E02;
pub const GL_DECR: GLenum = 0x1E03;

pub const GL_DEPTH_COMPONENT: GLenum = 0x1902;
pub const GL_RED: GLenum = 0x1903;
pub const GL_RGB: GLenum = 0x1907;
pub const GL_RGBA: GLenum = 0x1908;
pub const GL_RG: GLenum = 0x8227;
pub const GL_RG_INTEGER: GLenum = 0x8228;
pub const GL_DEPTH_STENCIL: GLenum = 0x84F9;
pub const GL_RED_INTEGER: GLenum = 0x8D94;
pub const GL_RGBA_INTEGER: GLenum = 0x8D99;

pub const GL_COLOR: GLenum = 0x1800;

pub const GL_R8: GLint = 0x8229;
pub const GL_R16: GLint = 0x822A;
pub const GL_RG8: GLint = 0x822B;
pub const GL_R16F: GLint = 0x822D;
pub const GL_R32F: GLint = 0x822E;
pub const GL_RG16F: GLint = 0x822F;
pub const GL_R16UI: GLint = 0x8234;
pub const GL_R32I: GLint = 0x8235;
pub const GL_R32UI: GLint = 0x8236;
pub const GL_RGBA8: GLint = 0x8058;
pub const GL_RGB10_A2: GLint = 0x8059;
pub const GL_RGBA16: GLint = 0x805B;
pub const GL_SRGB8_ALPHA8: GLint = 0x8C43;
pub const GL_R11F_G11F_B10F: GLint = 0x8C3A;
pub const GL_RGBA32F: GLint = 0x8814;
pub const GL_RGBA16F: GLint = 0x881A;
pub const GL_RGBA32UI: GLint = 0x8D70;
pub const GL_RGBA16UI: GLint = 0x8D76;
pub const GL_RGBA32I: GLint = 0x8D82;
pub const GL_R8_SNORM: GLint = 0x8F94;
pub const GL_RGBA8_SNORM: GLint = 0x8F97;
pub const GL_R16_SNORM: GLint = 0x8F98;
pub const GL_RGBA16_SNORM: GLint = 0x8F9B;
pub const GL_DEPTH24_STENCIL8: GLint = 0x88F0;
pub const GL_DEPTH_COMPONENT32F: GLint = 0x8CAC;
pub const GL_DEPTH32F_STENCIL8: GLint = 0x8CAD;

// Compressed texture internal formats (S3TC, RGTC, BPTC)
pub const GL_COMPRESSED_RGBA_S3TC_DXT1_EXT: GLenum = 0x83F1;
pub const GL_COMPRESSED_RGBA_S3TC_DXT3_EXT: GLenum = 0x83F2;
pub const GL_COMPRESSED_RGBA_S3TC_DXT5_EXT: GLenum = 0x83F3;
pub const GL_COMPRESSED_SRGB_ALPHA_S3TC_DXT1_EXT: GLenum = 0x8C4D;
pub const GL_COMPRESSED_SRGB_ALPHA_S3TC_DXT5_EXT: GLenum = 0x8C4F;
pub const GL_COMPRESSED_RED_RGTC1: GLenum = 0x8DBB;
pub const GL_COMPRESSED_SIGNED_RED_RGTC1: GLenum = 0x8DBC;
pub const GL_COMPRESSED_RG_RGTC2: GLenum = 0x8DBD;
pub const GL_COMPRESSED_RGBA_BPTC_UNORM: GLenum = 0x8E8C;
pub const GL_COMPRESSED_SRGB_ALPHA_BPTC_UNORM: GLenum = 0x8E8D;
pub const GL_COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT: GLenum = 0x8E8F;

pub const GL_VENDOR: GLenum = 0x1F00;
pub const GL_RENDERER: GLenum = 0x1F01;
pub const GL_VERSION: GLenum = 0x1F02;
pub const GL_EXTENSIONS: GLenum = 0x1F03;
pub const GL_NUM_EXTENSIONS: GLenum = 0x821D;
pub const GL_SHADING_LANGUAGE_VERSION: GLenum = 0x8B8C;

pub const GL_TEXTURE_2D: GLenum = 0x0DE1;
pub const GL_TEXTURE_3D: GLenum = 0x806F;
pub const GL_TEXTURE_CUBE_MAP: GLenum = 0x8513;
pub const GL_TEXTURE_CUBE_MAP_POSITIVE_X: GLenum = 0x8515;
pub const GL_TEXTURE_2D_ARRAY: GLenum = 0x8C1A;
pub const GL_TEXTURE_CUBE_MAP_ARRAY: GLenum = 0x9009;
pub const GL_TEXTURE0: GLenum = 0x84C0;

pub const GL_TEXTURE_MAG_FILTER: GLenum = 0x2800;
pub const GL_TEXTURE_MIN_FILTER: GLenum = 0x2801;
pub const GL_TEXTURE_WRAP_S: GLenum = 0x2802;
pub const GL_TEXTURE_WRAP_T: GLenum = 0x2803;
pub const GL_TEXTURE_WRAP_R: GLenum = 0x8072;
pub const GL_TEXTURE_BASE_LEVEL: GLenum = 0x813C;
pub const GL_TEXTURE_MAX_LEVEL: GLenum = 0x813D;
pub const GL_TEXTURE_COMPARE_MODE: GLenum = 0x884C;
pub const GL_TEXTURE_COMPARE_FUNC: GLenum = 0x884D;
pub const GL_COMPARE_REF_TO_TEXTURE: GLint = 0x884E;

pub const GL_NEAREST: GLint = 0x2600;
pub const GL_LINEAR: GLint = 0x2601;
pub const GL_NEAREST_MIPMAP_NEAREST: GLint = 0x2700;
pub const GL_LINEAR_MIPMAP_LINEAR: GLint = 0x2703;
pub const GL_REPEAT: GLint = 0x2901;
pub const GL_CLAMP_TO_EDGE: GLint = 0x812F;
pub const GL_MIRRORED_REPEAT: GLint = 0x8370;

pub const GL_PARAMETER_BUFFER: GLenum = 0x80EE;
pub const GL_ARRAY_BUFFER: GLenum = 0x8892;
pub const GL_ELEMENT_ARRAY_BUFFER: GLenum = 0x8893;
pub const GL_PIXEL_PACK_BUFFER: GLenum = 0x88EB;
pub const GL_PIXEL_UNPACK_BUFFER: GLenum = 0x88EC;
pub const GL_UNIFORM_BUFFER: GLenum = 0x8A11;
pub const GL_TRANSFORM_FEEDBACK_BUFFER: GLenum = 0x8C8E;
pub const GL_COPY_READ_BUFFER: GLenum = 0x8F36;
pub const GL_COPY_WRITE_BUFFER: GLenum = 0x8F37;
pub const GL_DRAW_INDIRECT_BUFFER: GLenum = 0x8F3F;
pub const GL_SHADER_STORAGE_BUFFER: GLenum = 0x90D2;
pub const GL_DISPATCH_INDIRECT_BUFFER: GLenum = 0x90EE;
pub const GL_ATOMIC_COUNTER_BUFFER: GLenum = 0x92C0;

pub const GL_STREAM_DRAW: GLenum = 0x88E0;
pub const GL_STREAM_READ: GLenum = 0x88E1;
pub const GL_STATIC_DRAW: GLenum = 0x88E4;
pub const GL_STATIC_READ: GLenum = 0x88E5;
pub const GL_DYNAMIC_DRAW: GLenum = 0x88E8;
pub const GL_DYNAMIC_READ: GLenum = 0x88E9;
pub const GL_DYNAMIC_COPY: GLenum = 0x88EA;

pub const GL_MAP_READ_BIT: GLbitfield = 0x0001;
pub const GL_MAP_WRITE_BIT: GLbitfield = 0x0002;
pub const GL_MAP_INVALIDATE_RANGE_BIT: GLbitfield = 0x0004;
pub const GL_MAP_INVALIDATE_BUFFER_BIT: GLbitfield = 0x0008;
pub const GL_MAP_UNSYNCHRONIZED_BIT: GLbitfield = 0x0020;
pub const GL_MAP_PERSISTENT_BIT: GLbitfield = 0x0040;
pub const GL_MAP_COHERENT_BIT: GLbitfield = 0x0080;
pub const GL_DYNAMIC_STORAGE_BIT: GLbitfield = 0x0100;

pub const GL_READ_ONLY: GLenum = 0x88B8;
pub const GL_WRITE_ONLY: GLenum = 0x88B9;
pub const GL_READ_WRITE: GLenum = 0x88BA;

pub const GL_FRAGMENT_SHADER: GLenum = 0x8B30;
pub const GL_VERTEX_SHADER: GLenum = 0x8B31;
pub const GL_GEOMETRY_SHADER: GLenum = 0x8DD9;
pub const GL_TESS_EVALUATION_SHADER: GLenum = 0x8E87;
pub const GL_TESS_CONTROL_SHADER: GLenum = 0x8E88;
pub const GL_COMPUTE_SHADER: GLenum = 0x91B9;
pub const GL_VERTEX_SHADER_BIT: GLbitfield = 0x0000_0001;
pub const GL_FRAGMENT_SHADER_BIT: GLbitfield = 0x0000_0002;
pub const GL_COMPILE_STATUS: GLenum = 0x8B81;
pub const GL_LINK_STATUS: GLenum = 0x8B82;
pub const GL_INFO_LOG_LENGTH: GLenum = 0x8B84;
pub const GL_INTERLEAVED_ATTRIBS: GLenum = 0x8C8C;

pub const GL_READ_FRAMEBUFFER: GLenum = 0x8CA8;
pub const GL_DRAW_FRAMEBUFFER: GLenum = 0x8CA9;
pub const GL_FRAMEBUFFER: GLenum = 0x8D40;
pub const GL_RENDERBUFFER: GLenum = 0x8D41;
pub const GL_COLOR_ATTACHMENT0: GLenum = 0x8CE0;
pub const GL_DEPTH_ATTACHMENT: GLenum = 0x8D00;
pub const GL_STENCIL_ATTACHMENT: GLenum = 0x8D20;
pub const GL_DEPTH_STENCIL_ATTACHMENT: GLenum = 0x821A;
pub const GL_FRAMEBUFFER_COMPLETE: GLenum = 0x8CD5;

pub const GL_SYNC_GPU_COMMANDS_COMPLETE: GLenum = 0x9117;
pub const GL_SYNC_FLUSH_COMMANDS_BIT: GLbitfield = 0x0000_0001;
pub const GL_ALREADY_SIGNALED: GLenum = 0x911A;
pub const GL_TIMEOUT_EXPIRED: GLenum = 0x911B;
pub const GL_CONDITION_SATISFIED: GLenum = 0x911C;
pub const GL_WAIT_FAILED: GLenum = 0x911D;
pub const GL_TIMEOUT_IGNORED: GLuint64 = 0xFFFF_FFFF_FFFF_FFFF;

pub const GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT: GLbitfield = 0x0000_0001;
pub const GL_ELEMENT_ARRAY_BARRIER_BIT: GLbitfield = 0x0000_0002;
pub const GL_UNIFORM_BARRIER_BIT: GLbitfield = 0x0000_0004;
pub const GL_TEXTURE_FETCH_BARRIER_BIT: GLbitfield = 0x0000_0008;
pub const GL_SHADER_IMAGE_ACCESS_BARRIER_BIT: GLbitfield = 0x0000_0020;
pub const GL_COMMAND_BARRIER_BIT: GLbitfield = 0x0000_0040;
pub const GL_PIXEL_BUFFER_BARRIER_BIT: GLbitfield = 0x0000_0080;
pub const GL_TEXTURE_UPDATE_BARRIER_BIT: GLbitfield = 0x0000_0100;
pub const GL_BUFFER_UPDATE_BARRIER_BIT: GLbitfield = 0x0000_0200;
pub const GL_FRAMEBUFFER_BARRIER_BIT: GLbitfield = 0x0000_0400;
pub const GL_TRANSFORM_FEEDBACK_BARRIER_BIT: GLbitfield = 0x0000_0800;
pub const GL_ATOMIC_COUNTER_BARRIER_BIT: GLbitfield = 0x0000_1000;
pub const GL_SHADER_STORAGE_BARRIER_BIT: GLbitfield = 0x0000_2000;
pub const GL_CLIENT_MAPPED_BUFFER_BARRIER_BIT: GLbitfield = 0x0000_4000;
pub const GL_ALL_BARRIER_BITS: GLbitfield = 0xFFFF_FFFF;

pub const GL_QUERY_RESULT: GLenum = 0x8866;
pub const GL_QUERY_RESULT_AVAILABLE: GLenum = 0x8867;
pub const GL_TIME_ELAPSED: GLenum = 0x88BF;
pub const GL_SAMPLES_PASSED: GLenum = 0x8914;
pub const GL_ANY_SAMPLES_PASSED: GLenum = 0x8C2F;
pub const GL_PRIMITIVES_GENERATED: GLenum = 0x8C87;
pub const GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN: GLenum = 0x8C88;
pub const GL_TIMESTAMP: GLenum = 0x8E28;

// ---------------------------------------------------------------------------
// Win32 / WGL FFI
// ---------------------------------------------------------------------------
#[cfg(windows)]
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

#[cfg(windows)]
const _: () = assert!(size_of::<PixelFormatDescriptor>() == 40);

#[cfg(windows)]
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

#[cfg(windows)]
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

// WGL function types
#[cfg(windows)]
type FnChoosePixelFormat = unsafe extern "system" fn(Hdc, *const PixelFormatDescriptor) -> i32;
#[cfg(windows)]
type FnSetPixelFormat =
    unsafe extern "system" fn(Hdc, i32, *const PixelFormatDescriptor) -> Bool;
#[cfg(windows)]
type FnSwapBuffers = unsafe extern "system" fn(Hdc) -> Bool;
#[cfg(windows)]
type FnWglCreateContext = unsafe extern "system" fn(Hdc) -> Hglrc;
#[cfg(windows)]
type FnWglDeleteContext = unsafe extern "system" fn(Hglrc) -> Bool;
#[cfg(windows)]
type FnWglMakeCurrent = unsafe extern "system" fn(Hdc, Hglrc) -> Bool;
#[cfg(windows)]
type FnWglGetProcAddress = unsafe extern "system" fn(*const c_char) -> Farproc;
#[cfg(windows)]
type FnWglCreateContextAttribsArb = unsafe extern "system" fn(Hdc, Hglrc, *const i32) -> Hglrc;
#[cfg(windows)]
pub type FnWglSwapIntervalExt = unsafe extern "system" fn(i32) -> Bool;

// GL 1.1 core functions exported directly from opengl32.dll
pub type FnGlGetString = unsafe extern "system" fn(GLenum) -> *const u8;
pub type FnGlGetError = unsafe extern "system" fn() -> GLenum;
pub type FnGlGetIntegerv = unsafe extern "system" fn(GLenum, *mut GLint);
pub type FnGlViewport = unsafe extern "system" fn(GLint, GLint, GLsizei, GLsizei);
pub type FnGlScissor = unsafe extern "system" fn(GLint, GLint, GLsizei, GLsizei);
pub type FnGlClearColor = unsafe extern "system" fn(GLfloat, GLfloat, GLfloat, GLfloat);
pub type FnGlClearDepth = unsafe extern "system" fn(GLdouble);
pub type FnGlClearStencil = unsafe extern "system" fn(GLint);
pub type FnGlClear = unsafe extern "system" fn(GLbitfield);
pub type FnGlDrawArrays = unsafe extern "system" fn(GLenum, GLint, GLsizei);
pub type FnGlDrawElements = unsafe extern "system" fn(GLenum, GLsizei, GLenum, *const c_void);
pub type FnGlPixelStorei = unsafe extern "system" fn(GLenum, GLint);
pub type FnGlReadPixels =
    unsafe extern "system" fn(GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, *mut c_void);
pub type FnGlFinish = unsafe extern "system" fn();
pub type FnGlFlush = unsafe extern "system" fn();
pub type FnGlEnable = unsafe extern "system" fn(GLenum);
pub type FnGlDisable = unsafe extern "system" fn(GLenum);
pub type FnGlBlendFunc = unsafe extern "system" fn(GLenum, GLenum);
pub type FnGlColorMask = unsafe extern "system" fn(GLboolean, GLboolean, GLboolean, GLboolean);
pub type FnGlDepthFunc = unsafe extern "system" fn(GLenum);
pub type FnGlDepthMask = unsafe extern "system" fn(GLboolean);
pub type FnGlStencilFunc = unsafe extern "system" fn(GLenum, GLint, GLuint);
pub type FnGlStencilOp = unsafe extern "system" fn(GLenum, GLenum, GLenum);
pub type FnGlStencilMask = unsafe extern "system" fn(GLuint);
pub type FnGlCullFace = unsafe extern "system" fn(GLenum);
pub type FnGlFrontFace = unsafe extern "system" fn(GLenum);
pub type FnGlPolygonMode = unsafe extern "system" fn(GLenum, GLenum);
pub type FnGlGenTextures = unsafe extern "system" fn(GLsizei, *mut GLuint);
pub type FnGlDeleteTextures = unsafe extern "system" fn(GLsizei, *const GLuint);
pub type FnGlBindTexture = unsafe extern "system" fn(GLenum, GLuint);
pub type FnGlTexImage2D = unsafe extern "system" fn(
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
pub type FnGlTexSubImage2D = unsafe extern "system" fn(
    GLenum,
    GLint,
    GLint,
    GLint,
    GLsizei,
    GLsizei,
    GLenum,
    GLenum,
    *const c_void,
);
pub type FnGlTexParameteri = unsafe extern "system" fn(GLenum, GLenum, GLint);
pub type FnGlReadBuffer = unsafe extern "system" fn(GLenum);
pub type FnGlDrawBuffer = unsafe extern "system" fn(GLenum);
pub type FnGlDepthRange = unsafe extern "system" fn(GLdouble, GLdouble);
pub type FnGlPolygonOffset = unsafe extern "system" fn(GLfloat, GLfloat);
pub type FnGlLogicOp = unsafe extern "system" fn(GLenum);
pub type FnGlBegin = unsafe extern "system" fn(GLenum);
pub type FnGlEnd = unsafe extern "system" fn();
pub type FnGlColor3f = unsafe extern "system" fn(GLfloat, GLfloat, GLfloat);
pub type FnGlVertex2f = unsafe extern "system" fn(GLfloat, GLfloat);

// GL 1.2 - 4.6 extension / core functions loaded via wglGetProcAddress
pub type FnGlActiveTexture = unsafe extern "system" fn(GLenum);
pub type FnGlBlendEquation = unsafe extern "system" fn(GLenum);
pub type FnGlTexImage3D = unsafe extern "system" fn(
    GLenum,
    GLint,
    GLint,
    GLsizei,
    GLsizei,
    GLsizei,
    GLint,
    GLenum,
    GLenum,
    *const c_void,
);
pub type FnGlTexSubImage3D = unsafe extern "system" fn(
    GLenum,
    GLint,
    GLint,
    GLint,
    GLint,
    GLsizei,
    GLsizei,
    GLsizei,
    GLenum,
    GLenum,
    *const c_void,
);
pub type FnGlGenerateMipmap = unsafe extern "system" fn(GLenum);

pub type FnGlCreateShader = unsafe extern "system" fn(GLenum) -> GLuint;
pub type FnGlShaderSource =
    unsafe extern "system" fn(GLuint, GLsizei, *const *const c_char, *const GLint);
pub type FnGlCompileShader = unsafe extern "system" fn(GLuint);
pub type FnGlGetShaderiv = unsafe extern "system" fn(GLuint, GLenum, *mut GLint);
pub type FnGlGetShaderInfoLog =
    unsafe extern "system" fn(GLuint, GLsizei, *mut GLsizei, *mut c_char);
pub type FnGlDeleteShader = unsafe extern "system" fn(GLuint);
pub type FnGlCreateProgram = unsafe extern "system" fn() -> GLuint;
pub type FnGlAttachShader = unsafe extern "system" fn(GLuint, GLuint);
pub type FnGlLinkProgram = unsafe extern "system" fn(GLuint);
pub type FnGlGetProgramiv = unsafe extern "system" fn(GLuint, GLenum, *mut GLint);
pub type FnGlGetProgramInfoLog =
    unsafe extern "system" fn(GLuint, GLsizei, *mut GLsizei, *mut c_char);
pub type FnGlUseProgram = unsafe extern "system" fn(GLuint);
pub type FnGlDeleteProgram = unsafe extern "system" fn(GLuint);
pub type FnGlGetUniformLocation = unsafe extern "system" fn(GLuint, *const c_char) -> GLint;
pub type FnGlUniform1i = unsafe extern "system" fn(GLint, GLint);
pub type FnGlUniform1ui = unsafe extern "system" fn(GLint, GLuint);
pub type FnGlUniform1f = unsafe extern "system" fn(GLint, GLfloat);
pub type FnGlUniform2f = unsafe extern "system" fn(GLint, GLfloat, GLfloat);
pub type FnGlUniform3f = unsafe extern "system" fn(GLint, GLfloat, GLfloat, GLfloat);
pub type FnGlUniform4f = unsafe extern "system" fn(GLint, GLfloat, GLfloat, GLfloat, GLfloat);
pub type FnGlUniform4ui = unsafe extern "system" fn(GLint, GLuint, GLuint, GLuint, GLuint);
pub type FnGlGetUniformBlockIndex = unsafe extern "system" fn(GLuint, *const c_char) -> GLuint;
pub type FnGlUniformBlockBinding = unsafe extern "system" fn(GLuint, GLuint, GLuint);

pub type FnGlGenVertexArrays = unsafe extern "system" fn(GLsizei, *mut GLuint);
pub type FnGlBindVertexArray = unsafe extern "system" fn(GLuint);
pub type FnGlDeleteVertexArrays = unsafe extern "system" fn(GLsizei, *const GLuint);
pub type FnGlGenBuffers = unsafe extern "system" fn(GLsizei, *mut GLuint);
pub type FnGlBindBuffer = unsafe extern "system" fn(GLenum, GLuint);
pub type FnGlBufferData = unsafe extern "system" fn(GLenum, GLsizeiptr, *const c_void, GLenum);
pub type FnGlBufferSubData = unsafe extern "system" fn(GLenum, GLintptr, GLsizeiptr, *const c_void);
pub type FnGlGetBufferSubData = unsafe extern "system" fn(GLenum, GLintptr, GLsizeiptr, *mut c_void);
pub type FnGlCopyBufferSubData =
    unsafe extern "system" fn(GLenum, GLenum, GLintptr, GLintptr, GLsizeiptr);
pub type FnGlMapBufferRange =
    unsafe extern "system" fn(GLenum, GLintptr, GLsizeiptr, GLbitfield) -> *mut c_void;
pub type FnGlUnmapBuffer = unsafe extern "system" fn(GLenum) -> GLboolean;
pub type FnGlDeleteBuffers = unsafe extern "system" fn(GLsizei, *const GLuint);
pub type FnGlBindBufferBase = unsafe extern "system" fn(GLenum, GLuint, GLuint);
pub type FnGlBindBufferRange =
    unsafe extern "system" fn(GLenum, GLuint, GLuint, GLintptr, GLsizeiptr);

pub type FnGlEnableVertexAttribArray = unsafe extern "system" fn(GLuint);
pub type FnGlDisableVertexAttribArray = unsafe extern "system" fn(GLuint);
pub type FnGlVertexAttribPointer =
    unsafe extern "system" fn(GLuint, GLint, GLenum, GLboolean, GLsizei, *const c_void);
pub type FnGlVertexAttribDivisor = unsafe extern "system" fn(GLuint, GLuint);

pub type FnGlDrawArraysInstanced = unsafe extern "system" fn(GLenum, GLint, GLsizei, GLsizei);
pub type FnGlDrawElementsInstanced =
    unsafe extern "system" fn(GLenum, GLsizei, GLenum, *const c_void, GLsizei);
pub type FnGlDrawElementsBaseVertex =
    unsafe extern "system" fn(GLenum, GLsizei, GLenum, *const c_void, GLint);

pub type FnGlGenFramebuffers = unsafe extern "system" fn(GLsizei, *mut GLuint);
pub type FnGlBindFramebuffer = unsafe extern "system" fn(GLenum, GLuint);
pub type FnGlFramebufferTexture2D =
    unsafe extern "system" fn(GLenum, GLenum, GLenum, GLuint, GLint);
pub type FnGlFramebufferRenderbuffer =
    unsafe extern "system" fn(GLenum, GLenum, GLenum, GLuint);
pub type FnGlCheckFramebufferStatus = unsafe extern "system" fn(GLenum) -> GLenum;
pub type FnGlDeleteFramebuffers = unsafe extern "system" fn(GLsizei, *const GLuint);
pub type FnGlDrawBuffers = unsafe extern "system" fn(GLsizei, *const GLenum);
pub type FnGlClearBufferfv = unsafe extern "system" fn(GLenum, GLint, *const GLfloat);
pub type FnGlClearBufferuiv = unsafe extern "system" fn(GLenum, GLint, *const GLuint);
pub type FnGlBlitFramebuffer = unsafe extern "system" fn(
    GLint,
    GLint,
    GLint,
    GLint,
    GLint,
    GLint,
    GLint,
    GLint,
    GLbitfield,
    GLenum,
);

pub type FnGlGenRenderbuffers = unsafe extern "system" fn(GLsizei, *mut GLuint);
pub type FnGlBindRenderbuffer = unsafe extern "system" fn(GLenum, GLuint);
pub type FnGlRenderbufferStorage = unsafe extern "system" fn(GLenum, GLenum, GLsizei, GLsizei);
pub type FnGlRenderbufferStorageMultisample =
    unsafe extern "system" fn(GLenum, GLsizei, GLenum, GLsizei, GLsizei);
pub type FnGlDeleteRenderbuffers = unsafe extern "system" fn(GLsizei, *const GLuint);

pub type FnGlGenSamplers = unsafe extern "system" fn(GLsizei, *mut GLuint);
pub type FnGlDeleteSamplers = unsafe extern "system" fn(GLsizei, *const GLuint);
pub type FnGlBindSampler = unsafe extern "system" fn(GLuint, GLuint);
pub type FnGlSamplerParameteri = unsafe extern "system" fn(GLuint, GLenum, GLint);

pub type FnGlFenceSync = unsafe extern "system" fn(GLenum, GLbitfield) -> GLsync;
pub type FnGlClientWaitSync = unsafe extern "system" fn(GLsync, GLbitfield, GLuint64) -> GLenum;
pub type FnGlWaitSync = unsafe extern "system" fn(GLsync, GLbitfield, GLuint64);
pub type FnGlDeleteSync = unsafe extern "system" fn(GLsync);

pub type FnGlGenQueries = unsafe extern "system" fn(GLsizei, *mut GLuint);
pub type FnGlDeleteQueries = unsafe extern "system" fn(GLsizei, *const GLuint);
pub type FnGlBeginQuery = unsafe extern "system" fn(GLenum, GLuint);
pub type FnGlEndQuery = unsafe extern "system" fn(GLenum);
pub type FnGlQueryCounter = unsafe extern "system" fn(GLuint, GLenum);
pub type FnGlGetQueryObjectuiv = unsafe extern "system" fn(GLuint, GLenum, *mut GLuint);
pub type FnGlGetQueryObjectui64v = unsafe extern "system" fn(GLuint, GLenum, *mut GLuint64);

pub type FnGlTransformFeedbackVaryings =
    unsafe extern "system" fn(GLuint, GLsizei, *const *const c_char, GLenum);
pub type FnGlBeginTransformFeedback = unsafe extern "system" fn(GLenum);
pub type FnGlEndTransformFeedback = unsafe extern "system" fn();

// GL 4.2 / 4.3 / 4.4 optional procs
pub type FnGlDispatchCompute = unsafe extern "system" fn(GLuint, GLuint, GLuint);
pub type FnGlDispatchComputeIndirect = unsafe extern "system" fn(GLintptr);
pub type FnGlMemoryBarrier = unsafe extern "system" fn(GLbitfield);
pub type FnGlBindImageTexture =
    unsafe extern "system" fn(GLuint, GLuint, GLint, GLboolean, GLint, GLenum, GLenum);
pub type FnGlTexStorage2D = unsafe extern "system" fn(GLenum, GLsizei, GLenum, GLsizei, GLsizei);
pub type FnGlTexStorage3D =
    unsafe extern "system" fn(GLenum, GLsizei, GLenum, GLsizei, GLsizei, GLsizei);
pub type FnGlDrawArraysIndirect = unsafe extern "system" fn(GLenum, *const c_void);
pub type FnGlDrawElementsIndirect = unsafe extern "system" fn(GLenum, GLenum, *const c_void);
pub type FnGlMultiDrawArraysIndirect =
    unsafe extern "system" fn(GLenum, *const c_void, GLsizei, GLsizei);
pub type FnGlMultiDrawElementsIndirect =
    unsafe extern "system" fn(GLenum, GLenum, *const c_void, GLsizei, GLsizei);
pub type FnGlCopyImageSubData = unsafe extern "system" fn(
    GLuint,
    GLenum,
    GLint,
    GLint,
    GLint,
    GLint,
    GLuint,
    GLenum,
    GLint,
    GLint,
    GLint,
    GLint,
    GLsizei,
    GLsizei,
    GLsizei,
);
pub type FnGlClearBufferData =
    unsafe extern "system" fn(GLenum, GLenum, GLenum, GLenum, *const c_void);
pub type FnGlClearBufferSubData =
    unsafe extern "system" fn(GLenum, GLenum, GLintptr, GLsizeiptr, GLenum, GLenum, *const c_void);
pub type FnGlBufferStorage =
    unsafe extern "system" fn(GLenum, GLsizeiptr, *const c_void, GLbitfield);
pub type FnGlClearTexImage =
    unsafe extern "system" fn(GLuint, GLint, GLenum, GLenum, *const c_void);

// GL 4.0 - 4.6 / DSA / SSO / Compressed / Shadow / IndirectCount optional procs
pub type FnGlGetStringi = unsafe extern "system" fn(GLenum, GLuint) -> *const u8;
pub type FnGlCompressedTexImage2D = unsafe extern "system" fn(
    GLenum,
    GLint,
    GLenum,
    GLsizei,
    GLsizei,
    GLint,
    GLsizei,
    *const c_void,
);
pub type FnGlCompressedTexSubImage2D = unsafe extern "system" fn(
    GLenum,
    GLint,
    GLint,
    GLint,
    GLsizei,
    GLsizei,
    GLenum,
    GLsizei,
    *const c_void,
);
pub type FnGlPatchParameteri = unsafe extern "system" fn(GLenum, GLint);
pub type FnGlClipControl = unsafe extern "system" fn(GLenum, GLenum);
pub type FnGlProvokingVertex = unsafe extern "system" fn(GLenum);
pub type FnGlFramebufferTexture = unsafe extern "system" fn(GLenum, GLenum, GLuint, GLint);
pub type FnGlFramebufferTextureLayer =
    unsafe extern "system" fn(GLenum, GLenum, GLuint, GLint, GLint);
pub type FnGlViewportIndexedf = unsafe extern "system" fn(GLuint, GLfloat, GLfloat, GLfloat, GLfloat);
pub type FnGlEnablei = unsafe extern "system" fn(GLenum, GLuint);
pub type FnGlDisablei = unsafe extern "system" fn(GLenum, GLuint);
pub type FnGlBlendFunci = unsafe extern "system" fn(GLuint, GLenum, GLenum);

pub type FnGlCreateShaderProgramv =
    unsafe extern "system" fn(GLenum, GLsizei, *const *const c_char) -> GLuint;
pub type FnGlGenProgramPipelines = unsafe extern "system" fn(GLsizei, *mut GLuint);
pub type FnGlCreateProgramPipelines = unsafe extern "system" fn(GLsizei, *mut GLuint);
pub type FnGlDeleteProgramPipelines = unsafe extern "system" fn(GLsizei, *const GLuint);
pub type FnGlBindProgramPipeline = unsafe extern "system" fn(GLuint);
pub type FnGlUseProgramStages = unsafe extern "system" fn(GLuint, GLbitfield, GLuint);
pub type FnGlProgramUniform4f =
    unsafe extern "system" fn(GLuint, GLint, GLfloat, GLfloat, GLfloat, GLfloat);
pub type FnGlProgramUniform1f = unsafe extern "system" fn(GLuint, GLint, GLfloat);

pub type FnGlTextureView = unsafe extern "system" fn(
    GLuint,
    GLenum,
    GLuint,
    GLenum,
    GLuint,
    GLuint,
    GLuint,
    GLuint,
);
pub type FnGlMultiDrawElementsIndirectCount =
    unsafe extern "system" fn(GLenum, GLenum, *const c_void, GLintptr, GLsizei, GLsizei);

// GL 4.5 Direct State Access (DSA)
pub type FnGlCreateBuffers = unsafe extern "system" fn(GLsizei, *mut GLuint);
pub type FnGlNamedBufferStorage =
    unsafe extern "system" fn(GLuint, GLsizeiptr, *const c_void, GLbitfield);
pub type FnGlNamedBufferSubData =
    unsafe extern "system" fn(GLuint, GLintptr, GLsizeiptr, *const c_void);
pub type FnGlCopyNamedBufferSubData =
    unsafe extern "system" fn(GLuint, GLuint, GLintptr, GLintptr, GLsizeiptr);
pub type FnGlGetNamedBufferSubData =
    unsafe extern "system" fn(GLuint, GLintptr, GLsizeiptr, *mut c_void);
pub type FnGlClearNamedBufferData =
    unsafe extern "system" fn(GLuint, GLenum, GLenum, GLenum, *const c_void);
pub type FnGlClearNamedBufferSubData =
    unsafe extern "system" fn(GLuint, GLenum, GLintptr, GLsizeiptr, GLenum, GLenum, *const c_void);
pub type FnGlMapNamedBufferRange =
    unsafe extern "system" fn(GLuint, GLintptr, GLsizeiptr, GLbitfield) -> *mut c_void;
pub type FnGlUnmapNamedBuffer = unsafe extern "system" fn(GLuint) -> GLboolean;

pub type FnGlCreateTextures = unsafe extern "system" fn(GLenum, GLsizei, *mut GLuint);
pub type FnGlTextureStorage2D =
    unsafe extern "system" fn(GLuint, GLsizei, GLenum, GLsizei, GLsizei);
pub type FnGlTextureSubImage2D = unsafe extern "system" fn(
    GLuint,
    GLint,
    GLint,
    GLint,
    GLsizei,
    GLsizei,
    GLenum,
    GLenum,
    *const c_void,
);
pub type FnGlTextureParameteri = unsafe extern "system" fn(GLuint, GLenum, GLint);
pub type FnGlGenerateTextureMipmap = unsafe extern "system" fn(GLuint);
pub type FnGlBindTextureUnit = unsafe extern "system" fn(GLuint, GLuint);

pub type FnGlCreateFramebuffers = unsafe extern "system" fn(GLsizei, *mut GLuint);
pub type FnGlNamedFramebufferTexture = unsafe extern "system" fn(GLuint, GLenum, GLuint, GLint);
pub type FnGlNamedFramebufferDrawBuffer = unsafe extern "system" fn(GLuint, GLenum);
pub type FnGlNamedFramebufferReadBuffer = unsafe extern "system" fn(GLuint, GLenum);
pub type FnGlCheckNamedFramebufferStatus = unsafe extern "system" fn(GLuint, GLenum) -> GLenum;
pub type FnGlClearNamedFramebufferfv =
    unsafe extern "system" fn(GLuint, GLenum, GLint, *const GLfloat);
pub type FnGlBlitNamedFramebuffer = unsafe extern "system" fn(
    GLuint,
    GLuint,
    GLint,
    GLint,
    GLint,
    GLint,
    GLint,
    GLint,
    GLint,
    GLint,
    GLbitfield,
    GLenum,
);

pub type FnGlCreateVertexArrays = unsafe extern "system" fn(GLsizei, *mut GLuint);
pub type FnGlVertexArrayVertexBuffer =
    unsafe extern "system" fn(GLuint, GLuint, GLuint, GLintptr, GLsizei);
pub type FnGlVertexArrayElementBuffer = unsafe extern "system" fn(GLuint, GLuint);
pub type FnGlEnableVertexArrayAttrib = unsafe extern "system" fn(GLuint, GLuint);
pub type FnGlVertexArrayAttribFormat =
    unsafe extern "system" fn(GLuint, GLuint, GLint, GLenum, GLboolean, GLuint);
pub type FnGlVertexArrayAttribBinding = unsafe extern "system" fn(GLuint, GLuint, GLuint);
pub type FnGlVertexArrayBindingDivisor = unsafe extern "system" fn(GLuint, GLuint, GLuint);

#[cfg(windows)]
mod platform {
    use super::*;

    /// Process-wide loaded `gdi32.dll` + `opengl32.dll` WGL handles (intentionally kept loaded
    /// for the process lifetime to avoid Mesa DLL unload/reload hazards).
    pub struct WglLib {
    opengl32_addr: usize,
    pub dll_path: String,
    pub is_mesa_standalone: bool,
    choose_pixel_format: FnChoosePixelFormat,
    set_pixel_format: FnSetPixelFormat,
    swap_buffers: FnSwapBuffers,
    wgl_create_context: FnWglCreateContext,
    wgl_delete_context: FnWglDeleteContext,
    wgl_make_current: FnWglMakeCurrent,
    wgl_get_proc_address: FnWglGetProcAddress,
    pub gl_get_string: FnGlGetString,
    pub gl_get_error: FnGlGetError,
    pub gl_get_integerv: FnGlGetIntegerv,
    pub gl_viewport: FnGlViewport,
    pub gl_scissor: FnGlScissor,
    pub gl_clear_color: FnGlClearColor,
    pub gl_clear_depth: FnGlClearDepth,
    pub gl_clear_stencil: FnGlClearStencil,
    pub gl_clear: FnGlClear,
    pub gl_draw_arrays: FnGlDrawArrays,
    pub gl_draw_elements: FnGlDrawElements,
    pub gl_pixel_storei: FnGlPixelStorei,
    pub gl_read_pixels: FnGlReadPixels,
    pub gl_finish: FnGlFinish,
    pub gl_flush: FnGlFlush,
    pub gl_enable: FnGlEnable,
    pub gl_disable: FnGlDisable,
    pub gl_blend_func: FnGlBlendFunc,
    pub gl_color_mask: FnGlColorMask,
    pub gl_depth_func: FnGlDepthFunc,
    pub gl_depth_mask: FnGlDepthMask,
    pub gl_stencil_func: FnGlStencilFunc,
    pub gl_stencil_op: FnGlStencilOp,
    pub gl_stencil_mask: FnGlStencilMask,
    pub gl_cull_face: FnGlCullFace,
    pub gl_front_face: FnGlFrontFace,
    pub gl_polygon_mode: FnGlPolygonMode,
    pub gl_gen_textures: FnGlGenTextures,
    pub gl_delete_textures: FnGlDeleteTextures,
    pub gl_bind_texture: FnGlBindTexture,
    pub gl_tex_image_2d: FnGlTexImage2D,
    pub gl_tex_sub_image_2d: FnGlTexSubImage2D,
    pub gl_tex_parameteri: FnGlTexParameteri,
    pub gl_read_buffer: Option<FnGlReadBuffer>,
    pub gl_draw_buffer: Option<FnGlDrawBuffer>,
    pub gl_depth_range: Option<FnGlDepthRange>,
    pub gl_polygon_offset: Option<FnGlPolygonOffset>,
    pub gl_logic_op: Option<FnGlLogicOp>,
    pub gl_begin: Option<FnGlBegin>,
    pub gl_end: Option<FnGlEnd>,
    pub gl_color3f: Option<FnGlColor3f>,
    pub gl_vertex2f: Option<FnGlVertex2f>,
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
    pub fn get() -> Result<&'static Self, String> {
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
        let is_mesa_standalone =
            unsafe { !GetProcAddress(opengl32, c"DrvSwapBuffers".as_ptr()).is_null() };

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
            gl_get_integerv: unsafe { load_sym(opengl32, "glGetIntegerv")? },
            gl_viewport: unsafe { load_sym(opengl32, "glViewport")? },
            gl_scissor: unsafe { load_sym(opengl32, "glScissor")? },
            gl_clear_color: unsafe { load_sym(opengl32, "glClearColor")? },
            gl_clear_depth: unsafe { load_sym(opengl32, "glClearDepth")? },
            gl_clear_stencil: unsafe { load_sym(opengl32, "glClearStencil")? },
            gl_clear: unsafe { load_sym(opengl32, "glClear")? },
            gl_draw_arrays: unsafe { load_sym(opengl32, "glDrawArrays")? },
            gl_draw_elements: unsafe { load_sym(opengl32, "glDrawElements")? },
            gl_pixel_storei: unsafe { load_sym(opengl32, "glPixelStorei")? },
            gl_read_pixels: unsafe { load_sym(opengl32, "glReadPixels")? },
            gl_finish: unsafe { load_sym(opengl32, "glFinish")? },
            gl_flush: unsafe { load_sym(opengl32, "glFlush")? },
            gl_enable: unsafe { load_sym(opengl32, "glEnable")? },
            gl_disable: unsafe { load_sym(opengl32, "glDisable")? },
            gl_blend_func: unsafe { load_sym(opengl32, "glBlendFunc")? },
            gl_color_mask: unsafe { load_sym(opengl32, "glColorMask")? },
            gl_depth_func: unsafe { load_sym(opengl32, "glDepthFunc")? },
            gl_depth_mask: unsafe { load_sym(opengl32, "glDepthMask")? },
            gl_stencil_func: unsafe { load_sym(opengl32, "glStencilFunc")? },
            gl_stencil_op: unsafe { load_sym(opengl32, "glStencilOp")? },
            gl_stencil_mask: unsafe { load_sym(opengl32, "glStencilMask")? },
            gl_cull_face: unsafe { load_sym(opengl32, "glCullFace")? },
            gl_front_face: unsafe { load_sym(opengl32, "glFrontFace")? },
            gl_polygon_mode: unsafe { load_sym(opengl32, "glPolygonMode")? },
            gl_gen_textures: unsafe { load_sym(opengl32, "glGenTextures")? },
            gl_delete_textures: unsafe { load_sym(opengl32, "glDeleteTextures")? },
            gl_bind_texture: unsafe { load_sym(opengl32, "glBindTexture")? },
            gl_tex_image_2d: unsafe { load_sym(opengl32, "glTexImage2D")? },
            gl_tex_sub_image_2d: unsafe { load_sym(opengl32, "glTexSubImage2D")? },
            gl_tex_parameteri: unsafe { load_sym(opengl32, "glTexParameteri")? },
            gl_read_buffer: unsafe { try_load_sym(opengl32, "glReadBuffer") },
            gl_draw_buffer: unsafe { try_load_sym(opengl32, "glDrawBuffer") },
            gl_depth_range: unsafe { try_load_sym(opengl32, "glDepthRange") },
            gl_polygon_offset: unsafe { try_load_sym(opengl32, "glPolygonOffset") },
            gl_logic_op: unsafe { try_load_sym(opengl32, "glLogicOp") },
            gl_begin: unsafe { try_load_sym(opengl32, "glBegin") },
            gl_end: unsafe { try_load_sym(opengl32, "glEnd") },
            gl_color3f: unsafe { try_load_sym(opengl32, "glColor3f") },
            gl_vertex2f: unsafe { try_load_sym(opengl32, "glVertex2f") },
        })
    }

    fn opengl32(&self) -> Hmodule {
        self.opengl32_addr as Hmodule
    }

    pub fn get_proc_raw(&self, name: &str) -> Option<Farproc> {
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

    pub unsafe fn get_proc<T>(&self, name: &str) -> Result<T, String> {
        let p = self
            .get_proc_raw(name)
            .ok_or_else(|| format!("missing OpenGL entry point: {name}"))?;
        Ok(unsafe { std::mem::transmute_copy::<Farproc, T>(&p) })
    }

    pub unsafe fn try_get_proc<T>(&self, name: &str) -> Option<T> {
        let p = self.get_proc_raw(name)?;
        Some(unsafe { std::mem::transmute_copy::<Farproc, T>(&p) })
    }

    pub fn query_gl_string(&self, name: GLenum) -> String {
        let ptr = unsafe { (self.gl_get_string)(name) };
        if ptr.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(ptr as *const c_char) }
                .to_string_lossy()
                .into_owned()
        }
    }

    pub fn drain_gl_errors(&self) -> Option<GLenum> {
        let mut first = None;
        for _ in 0..32 {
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

    pub fn make_current_raw(&self, hdc: Hdc, hglrc: Hglrc) -> Result<(), String> {
        if unsafe { (self.wgl_make_current)(hdc, hglrc) } == 0 {
            let err = unsafe { GetLastError() };
            Err(format!("wglMakeCurrent failed (err={err})"))
        } else {
            Ok(())
        }
    }

    pub fn unbind_current(&self) {
        unsafe {
            (self.wgl_make_current)(ptr::null_mut(), ptr::null_mut());
        }
    }

    pub fn setup_window_pixel_format(&self, hdc: Hdc) -> Result<(), String> {
        let pfd = PixelFormatDescriptor::rgba32_double_buffered();
        let pf = unsafe { (self.choose_pixel_format)(hdc, &pfd) };
        if pf == 0 {
            let err = unsafe { GetLastError() };
            return Err(format!("ChoosePixelFormat failed (err={err})"));
        }
        if unsafe { (self.set_pixel_format)(hdc, pf, &pfd) } == 0 {
            let err = unsafe { GetLastError() };
            return Err(format!("SetPixelFormat(pf={pf}) failed (err={err})"));
        }
        Ok(())
    }
}

/// Secondary WGL context sharing object namespace (textures, buffers, syncs, shaders)
/// with the primary `GlContext`. Deletes only its own `HGLRC` on drop.
pub struct SharedWglContext {
    wgl: &'static WglLib,
    hglrc: Hglrc,
    default_hdc: Hdc,
}

impl SharedWglContext {
    pub fn make_current(&self) -> Result<(), String> {
        self.wgl.make_current_raw(self.default_hdc, self.hglrc)
    }

    pub fn make_current_on(&self, hdc: Hdc) -> Result<(), String> {
        self.wgl.make_current_raw(hdc, self.hglrc)
    }

    pub fn hglrc_addr(&self) -> usize {
        self.hglrc as usize
    }

    pub fn thread_token(&self) -> SharedCtxThreadToken {
        SharedCtxThreadToken {
            wgl: self.wgl,
            hglrc_addr: self.hglrc as usize,
        }
    }
}

pub struct SharedCtxThreadToken {
    wgl: &'static WglLib,
    hglrc_addr: usize,
}

pub struct WorkerCtxGuard {
    wgl: &'static WglLib,
    _win: TestWindow,
}

impl SharedCtxThreadToken {
    pub fn bind_current(self) -> Result<WorkerCtxGuard, String> {
        let win2 = TestWindow::new("Helios GL Shared Thread2", 64, 64, false)?;
        self.wgl.setup_window_pixel_format(win2.hdc())?;
        self.wgl.make_current_raw(win2.hdc(), self.hglrc_addr as Hglrc)?;
        Ok(WorkerCtxGuard {
            wgl: self.wgl,
            _win: win2,
        })
    }
}

impl Drop for WorkerCtxGuard {
    fn drop(&mut self) {
        self.wgl.unbind_current();
    }
}

impl Drop for SharedWglContext {
    fn drop(&mut self) {
        if !self.hglrc.is_null() {
            unsafe {
                (self.wgl.wgl_delete_context)(self.hglrc);
            }
            self.hglrc = ptr::null_mut();
        }
    }
}

/// Active WGL context bound to a `TestWindow` HDC, with automatic cleanup on `Drop`.
pub struct GlContext {
    pub wgl: &'static WglLib,
    pub win: TestWindow,
    hglrc: Hglrc,
    create_attribs: Option<FnWglCreateContextAttribsArb>,
    ctx_attribs: Option<(i32, i32, i32)>,
    pub vendor: String,
    pub renderer: String,
    pub version_str: String,
    pub glsl_version: String,
    pub version: GlVersion,
    pub profile: &'static str,
    pub swap_interval_ext: Option<FnWglSwapIntervalExt>,
}

impl GlContext {
    pub fn create(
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

        // Upgrade to OpenGL 4.6 / 4.5 / 4.3 / 3.3 Core Profile via wglCreateContextAttribsARB.
        wd.beat("upgrade_core_context", 0);
        let mut active_ctx = legacy_ctx;
        let mut profile = "legacy";
        let mut saved_create_attribs: Option<FnWglCreateContextAttribsArb> = None;
        let mut saved_ctx_attribs: Option<(i32, i32, i32)> = None;

        if let Some(raw_fn) = wgl.get_proc_raw("wglCreateContextAttribsARB") {
            let create_attribs: FnWglCreateContextAttribsArb = unsafe { transmute(raw_fn) };
            saved_create_attribs = Some(create_attribs);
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
                let upgraded = unsafe { create_attribs(hdc, ptr::null_mut(), attribs.as_ptr()) };
                if !upgraded.is_null() {
                    if unsafe { (wgl.wgl_make_current)(hdc, upgraded) } != 0 {
                        unsafe {
                            (wgl.wgl_delete_context)(legacy_ctx);
                        }
                        active_ctx = upgraded;
                        profile = label;
                        saved_ctx_attribs = Some((maj, min, mask));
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
        let _ = wgl.drain_gl_errors();

        let swap_interval_ext = wgl
            .get_proc_raw("wglSwapIntervalEXT")
            .map(|p| unsafe { transmute::<Farproc, FnWglSwapIntervalExt>(p) });

        Ok(Self {
            wgl,
            win,
            hglrc: active_ctx,
            create_attribs: saved_create_attribs,
            ctx_attribs: saved_ctx_attribs,
            vendor,
            renderer,
            version_str,
            glsl_version,
            version,
            profile,
            swap_interval_ext,
        })
    }

    /// Create a secondary WGL context sharing buffers, textures, sync objects, shaders, and programs
    /// with this primary context (using `wglCreateContextAttribsARB` with `hShareContext`).
    pub fn create_shared_context(&self) -> Result<SharedWglContext, String> {
        let create_attribs = self
            .create_attribs
            .ok_or_else(|| "wglCreateContextAttribsARB unavailable".to_string())?;
        let (maj, min, mask) = self
            .ctx_attribs
            .unwrap_or((self.version.major as i32, self.version.minor as i32, WGL_CONTEXT_CORE_PROFILE_BIT_ARB));
        let attribs = [
            WGL_CONTEXT_MAJOR_VERSION_ARB,
            maj,
            WGL_CONTEXT_MINOR_VERSION_ARB,
            min,
            WGL_CONTEXT_PROFILE_MASK_ARB,
            mask,
            0,
        ];
        let shared = unsafe { create_attribs(self.win.hdc(), self.hglrc, attribs.as_ptr()) };
        if shared.is_null() {
            let err = unsafe { GetLastError() };
            return Err(format!(
                "wglCreateContextAttribsARB(shared GL {maj}.{min}) failed (err={err})"
            ));
        }
        Ok(SharedWglContext {
            wgl: self.wgl,
            hglrc: shared,
            default_hdc: self.win.hdc(),
        })
    }

    pub fn make_current(&self) -> Result<(), String> {
        if unsafe { (self.wgl.wgl_make_current)(self.win.hdc(), self.hglrc) } == 0 {
            let err = unsafe { GetLastError() };
            Err(format!("wglMakeCurrent failed (err={err})"))
        } else {
            Ok(())
        }
    }

    pub fn create_offscreen(
        title: &str,
        width: u32,
        height: u32,
        wd: &WatchdogHandle,
    ) -> Result<Self, String> {
        Self::create(title, width, height, false, wd)
    }

    pub fn is_windowed(&self) -> bool {
        true
    }

    pub fn has_default_framebuffer(&self) -> bool {
        true
    }

    pub fn has_swap_interval(&self) -> bool {
        self.swap_interval_ext.is_some()
    }

    pub fn set_swap_interval(&self, interval: i32) -> Option<bool> {
        self.swap_interval_ext.map(|f| unsafe { f(interval) != 0 })
    }

    pub fn swap_buffers(&self) -> Result<(), String> {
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
} // mod platform (windows)

#[cfg(target_os = "linux")]
mod platform {
    use super::*;
    use std::ffi::{c_int, c_long, c_uint, c_ulong};

    type EglDisplay = *mut c_void;
    type EglConfig = *mut c_void;
    type EglContext = *mut c_void;
    type EglSurface = *mut c_void;
    type EglNativeDisplayType = *mut c_void;
    type EglNativeWindowType = usize;
    type EglInt = i32;
    type EglEnum = u32;
    type EglBoolean = u32;
    type EglAttrib = isize;

    const EGL_FALSE: EglBoolean = 0;
    const EGL_NONE: EglInt = 0x3038;
    const EGL_ALPHA_SIZE: EglInt = 0x3021;
    const EGL_BLUE_SIZE: EglInt = 0x3022;
    const EGL_GREEN_SIZE: EglInt = 0x3023;
    const EGL_RED_SIZE: EglInt = 0x3024;
    const EGL_DEPTH_SIZE: EglInt = 0x3025;
    const EGL_STENCIL_SIZE: EglInt = 0x3026;
    const EGL_NATIVE_VISUAL_ID: EglInt = 0x302E;
    const EGL_SURFACE_TYPE: EglInt = 0x3033;
    const EGL_PBUFFER_BIT: EglInt = 0x0001;
    const EGL_WINDOW_BIT: EglInt = 0x0004;
    const EGL_RENDERABLE_TYPE: EglInt = 0x3040;
    const EGL_OPENGL_BIT: EglInt = 0x0008;
    const EGL_OPENGL_API: EglEnum = 0x30A2;
    const EGL_HEIGHT: EglInt = 0x3056;
    const EGL_WIDTH: EglInt = 0x3057;
    const EGL_CONTEXT_MAJOR_VERSION: EglInt = 0x3098;
    const EGL_CONTEXT_MINOR_VERSION: EglInt = 0x30FB;
    const EGL_CONTEXT_OPENGL_PROFILE_MASK: EglInt = 0x30FD;
    const EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT: EglInt = 0x0000_0001;
    const EGL_CONTEXT_OPENGL_COMPATIBILITY_PROFILE_BIT: EglInt = 0x0000_0002;
    const EGL_PLATFORM_X11_KHR: EglEnum = 0x31D5;
    const EGL_PLATFORM_SURFACELESS_MESA: EglEnum = 0x31DD;

    type FnEglGetError = unsafe extern "C" fn() -> EglInt;
    type FnEglGetDisplay = unsafe extern "C" fn(EglNativeDisplayType) -> EglDisplay;
    type FnEglGetPlatformDisplay =
        unsafe extern "C" fn(EglEnum, *mut c_void, *const EglAttrib) -> EglDisplay;
    type FnEglGetPlatformDisplayExt =
        unsafe extern "C" fn(EglEnum, *mut c_void, *const EglInt) -> EglDisplay;
    type FnEglInitialize = unsafe extern "C" fn(EglDisplay, *mut EglInt, *mut EglInt) -> EglBoolean;
    type FnEglTerminate = unsafe extern "C" fn(EglDisplay) -> EglBoolean;
    type FnEglBindApi = unsafe extern "C" fn(EglEnum) -> EglBoolean;
    type FnEglChooseConfig =
        unsafe extern "C" fn(EglDisplay, *const EglInt, *mut EglConfig, EglInt, *mut EglInt) -> EglBoolean;
    type FnEglGetConfigAttrib =
        unsafe extern "C" fn(EglDisplay, EglConfig, EglInt, *mut EglInt) -> EglBoolean;
    type FnEglCreatePbufferSurface =
        unsafe extern "C" fn(EglDisplay, EglConfig, *const EglInt) -> EglSurface;
    type FnEglCreateWindowSurface =
        unsafe extern "C" fn(EglDisplay, EglConfig, EglNativeWindowType, *const EglInt) -> EglSurface;
    type FnEglDestroySurface = unsafe extern "C" fn(EglDisplay, EglSurface) -> EglBoolean;
    type FnEglCreateContext =
        unsafe extern "C" fn(EglDisplay, EglConfig, EglContext, *const EglInt) -> EglContext;
    type FnEglDestroyContext = unsafe extern "C" fn(EglDisplay, EglContext) -> EglBoolean;
    type FnEglMakeCurrent =
        unsafe extern "C" fn(EglDisplay, EglSurface, EglSurface, EglContext) -> EglBoolean;
    type FnEglSwapBuffers = unsafe extern "C" fn(EglDisplay, EglSurface) -> EglBoolean;
    type FnEglSwapInterval = unsafe extern "C" fn(EglDisplay, EglInt) -> EglBoolean;
    type FnEglGetProcAddress = unsafe extern "C" fn(*const c_char) -> Farproc;
    type FnEglGetCurrentDisplay = unsafe extern "C" fn() -> EglDisplay;

    // Optional dynamic X11 FFI (zero compile-time link deps)
    const CW_OVERRIDE_REDIRECT: c_ulong = 1 << 9;

    #[repr(C)]
    struct XSetWindowAttributes {
        background_pixmap: c_ulong,
        background_pixel: c_ulong,
        border_pixmap: c_ulong,
        border_pixel: c_ulong,
        bit_gravity: c_int,
        win_gravity: c_int,
        backing_store: c_int,
        backing_planes: c_ulong,
        backing_pixel: c_ulong,
        save_under: c_int,
        event_mask: c_long,
        do_not_propagate_mask: c_long,
        override_redirect: c_int,
        colormap: c_ulong,
        cursor: c_ulong,
    }

    type FnXInitThreads = unsafe extern "C" fn() -> c_int;
    type FnXOpenDisplay = unsafe extern "C" fn(*const c_char) -> *mut c_void;
    type FnXCloseDisplay = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnXDefaultScreen = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnXRootWindow = unsafe extern "C" fn(*mut c_void, c_int) -> c_ulong;
    type FnXDefaultVisual = unsafe extern "C" fn(*mut c_void, c_int) -> *mut c_void;
    type FnXVisualIdFromVisual = unsafe extern "C" fn(*mut c_void) -> c_ulong;
    type FnXCreateSimpleWindow = unsafe extern "C" fn(
        *mut c_void,
        c_ulong,
        c_int,
        c_int,
        c_uint,
        c_uint,
        c_uint,
        c_ulong,
        c_ulong,
    ) -> c_ulong;
    type FnXChangeWindowAttributes =
        unsafe extern "C" fn(*mut c_void, c_ulong, c_ulong, *mut XSetWindowAttributes) -> c_int;
    type FnXStoreName = unsafe extern "C" fn(*mut c_void, c_ulong, *const c_char) -> c_int;
    type FnXMapWindow = unsafe extern "C" fn(*mut c_void, c_ulong) -> c_int;
    type FnXResizeWindow = unsafe extern "C" fn(*mut c_void, c_ulong, c_uint, c_uint) -> c_int;
    type FnXFlush = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnXSync = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
    type FnXPending = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnXNextEvent = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
    type FnXDestroyWindow = unsafe extern "C" fn(*mut c_void, c_ulong) -> c_int;

    struct X11Lib {
        _lib: libloading::Library,
        x_open_display: FnXOpenDisplay,
        x_close_display: FnXCloseDisplay,
        x_default_screen: FnXDefaultScreen,
        x_root_window: FnXRootWindow,
        x_default_visual: Option<FnXDefaultVisual>,
        x_visual_id_from_visual: Option<FnXVisualIdFromVisual>,
        x_create_simple_window: FnXCreateSimpleWindow,
        x_change_window_attributes: Option<FnXChangeWindowAttributes>,
        x_store_name: Option<FnXStoreName>,
        x_map_window: FnXMapWindow,
        x_resize_window: FnXResizeWindow,
        x_flush: FnXFlush,
        x_sync: Option<FnXSync>,
        x_pending: Option<FnXPending>,
        x_next_event: Option<FnXNextEvent>,
        x_destroy_window: FnXDestroyWindow,
    }

    // SAFETY: Process-wide loaded shared object and immutable C function pointers.
    unsafe impl Send for X11Lib {}
    unsafe impl Sync for X11Lib {}

    static X11_LIB: OnceLock<Result<X11Lib, String>> = OnceLock::new();

    unsafe fn load_lib_sym<T: Copy>(lib: &libloading::Library, name: &[u8]) -> Result<T, String> {
        let sym: libloading::Symbol<'_, T> = unsafe { lib.get(name) }
            .map_err(|e| format!("missing symbol {}: {e}", String::from_utf8_lossy(name)))?;
        Ok(*sym)
    }

    unsafe fn try_load_lib_sym<T: Copy>(lib: &libloading::Library, name: &[u8]) -> Option<T> {
        let sym: libloading::Symbol<'_, T> = unsafe { lib.get(name) }.ok()?;
        Some(*sym)
    }

    impl X11Lib {
        fn get() -> Result<&'static Self, String> {
            match X11_LIB.get_or_init(Self::load) {
                Ok(lib) => Ok(lib),
                Err(e) => Err(e.clone()),
            }
        }

        fn load() -> Result<Self, String> {
            let lib = unsafe {
                libloading::Library::new("libX11.so.6")
                    .or_else(|_| libloading::Library::new("libX11.so"))
            }
            .map_err(|e| format!("failed to load libX11.so.6: {e}"))?;

            if let Some(init_threads) = unsafe { try_load_lib_sym::<FnXInitThreads>(&lib, b"XInitThreads\0") } {
                unsafe { init_threads(); }
            }

            Ok(Self {
                x_open_display: unsafe { load_lib_sym(&lib, b"XOpenDisplay\0")? },
                x_close_display: unsafe { load_lib_sym(&lib, b"XCloseDisplay\0")? },
                x_default_screen: unsafe { load_lib_sym(&lib, b"XDefaultScreen\0")? },
                x_root_window: unsafe { load_lib_sym(&lib, b"XRootWindow\0")? },
                x_default_visual: unsafe { try_load_lib_sym(&lib, b"XDefaultVisual\0") },
                x_visual_id_from_visual: unsafe { try_load_lib_sym(&lib, b"XVisualIDFromVisual\0") },
                x_create_simple_window: unsafe { load_lib_sym(&lib, b"XCreateSimpleWindow\0")? },
                x_change_window_attributes: unsafe {
                    try_load_lib_sym(&lib, b"XChangeWindowAttributes\0")
                },
                x_store_name: unsafe { try_load_lib_sym(&lib, b"XStoreName\0") },
                x_map_window: unsafe { load_lib_sym(&lib, b"XMapWindow\0")? },
                x_resize_window: unsafe { load_lib_sym(&lib, b"XResizeWindow\0")? },
                x_flush: unsafe { load_lib_sym(&lib, b"XFlush\0")? },
                x_sync: unsafe { try_load_lib_sym(&lib, b"XSync\0") },
                x_pending: unsafe { try_load_lib_sym(&lib, b"XPending\0") },
                x_next_event: unsafe { try_load_lib_sym(&lib, b"XNextEvent\0") },
                x_destroy_window: unsafe { load_lib_sym(&lib, b"XDestroyWindow\0")? },
                _lib: lib,
            })
        }
    }

    /// Minimal X11 or offscreen virtual window wrapper matching `TestWindow`'s interface.
    pub struct LinuxGlWindow {
        x11: Option<&'static X11Lib>,
        x_dpy: *mut c_void,
        x_win: c_ulong,
        default_visual_id: Option<c_ulong>,
        width: u32,
        height: u32,
    }

    impl LinuxGlWindow {
        fn offscreen(width: u32, height: u32) -> Self {
            Self {
                x11: None,
                x_dpy: ptr::null_mut(),
                x_win: 0,
                default_visual_id: None,
                width: width.max(1),
                height: height.max(1),
            }
        }

        fn try_x11(title: &str, width: u32, height: u32) -> Result<Self, String> {
            if std::env::var_os("DISPLAY").is_none_or(|v| v.is_empty()) {
                return Err("DISPLAY env var is unset".to_string());
            }
            let x11 = X11Lib::get()?;
            let x_dpy = unsafe { (x11.x_open_display)(ptr::null()) };
            if x_dpy.is_null() {
                return Err("XOpenDisplay(NULL) failed".to_string());
            }
            let screen = unsafe { (x11.x_default_screen)(x_dpy) };
            let root = unsafe { (x11.x_root_window)(x_dpy, screen) };
            let default_visual_id = match (x11.x_default_visual, x11.x_visual_id_from_visual) {
                (Some(dv), Some(vid)) => {
                    let vis = unsafe { dv(x_dpy, screen) };
                    if vis.is_null() { None } else { Some(unsafe { vid(vis) }) }
                }
                _ => None,
            };
            let w = width.max(1);
            let h = height.max(1);
            let x_win = unsafe {
                (x11.x_create_simple_window)(x_dpy, root, 0, 0, w as c_uint, h as c_uint, 0, 0, 0)
            };
            if x_win == 0 {
                unsafe { (x11.x_close_display)(x_dpy); }
                return Err("XCreateSimpleWindow failed".to_string());
            }
            if let Some(change_attrs) = x11.x_change_window_attributes {
                let mut attrs = XSetWindowAttributes {
                    background_pixmap: 0,
                    background_pixel: 0,
                    border_pixmap: 0,
                    border_pixel: 0,
                    bit_gravity: 0,
                    win_gravity: 0,
                    backing_store: 0,
                    backing_planes: 0,
                    backing_pixel: 0,
                    save_under: 0,
                    event_mask: 0,
                    do_not_propagate_mask: 0,
                    override_redirect: 1,
                    colormap: 0,
                    cursor: 0,
                };
                unsafe { change_attrs(x_dpy, x_win, CW_OVERRIDE_REDIRECT, &mut attrs); }
            }
            if let (Some(store_name), Ok(ctitle)) = (x11.x_store_name, CString::new(title)) {
                unsafe { store_name(x_dpy, x_win, ctitle.as_ptr()); }
            }
            unsafe {
                (x11.x_map_window)(x_dpy, x_win);
                if let Some(sync) = x11.x_sync {
                    sync(x_dpy, 0);
                } else {
                    (x11.x_flush)(x_dpy);
                }
            }
            Ok(Self {
                x11: Some(x11),
                x_dpy,
                x_win,
                default_visual_id,
                width: w,
                height: h,
            })
        }

        pub fn width(&self) -> u32 {
            self.width
        }

        pub fn height(&self) -> u32 {
            self.height
        }

        pub fn pump_messages(&mut self) -> bool {
            if let Some(x11) = self.x11 {
                if !self.x_dpy.is_null() {
                    if let (Some(pending), Some(next_ev)) = (x11.x_pending, x11.x_next_event) {
                        let mut ev = [0 as c_long; 24];
                        let mut drained = 0u32;
                        while drained < 256 && unsafe { pending(self.x_dpy) } > 0 {
                            unsafe { next_ev(self.x_dpy, ev.as_mut_ptr() as *mut c_void); }
                            drained += 1;
                        }
                    }
                }
            }
            true
        }

        pub fn resize(&mut self, w: u32, h: u32) -> Result<(), String> {
            let nw = w.max(1);
            let nh = h.max(1);
            if let Some(x11) = self.x11 {
                if !self.x_dpy.is_null() && self.x_win != 0 {
                    unsafe {
                        (x11.x_resize_window)(self.x_dpy, self.x_win, nw as c_uint, nh as c_uint);
                        if let Some(sync) = x11.x_sync {
                            sync(self.x_dpy, 0);
                        } else {
                            (x11.x_flush)(self.x_dpy);
                        }
                    }
                }
            }
            self.width = nw;
            self.height = nh;
            Ok(())
        }
    }

    impl Drop for LinuxGlWindow {
        fn drop(&mut self) {
            if let Some(x11) = self.x11 {
                unsafe {
                    if !self.x_dpy.is_null() {
                        if self.x_win != 0 {
                            (x11.x_destroy_window)(self.x_dpy, self.x_win);
                            self.x_win = 0;
                        }
                        (x11.x_flush)(self.x_dpy);
                        (x11.x_close_display)(self.x_dpy);
                        self.x_dpy = ptr::null_mut();
                    }
                }
            }
        }
    }

    /// Process-wide loaded `libEGL.so.1` (+ `libGL.so.1` fallback) handles on Linux.
    /// Named `WglLib` to keep all 207 OpenGL test cases platform-agnostic.
    pub struct WglLib {
        _egl_lib: libloading::Library,
        gl_lib: Option<libloading::Library>,
        pub dll_path: String,
        pub is_mesa_standalone: bool,
        offscreen_display: OnceLock<Result<usize, String>>,
        egl_get_error: FnEglGetError,
        egl_get_display: FnEglGetDisplay,
        egl_get_platform_display: Option<FnEglGetPlatformDisplay>,
        egl_get_platform_display_ext: Option<FnEglGetPlatformDisplayExt>,
        egl_initialize: FnEglInitialize,
        egl_terminate: FnEglTerminate,
        egl_bind_api: FnEglBindApi,
        egl_choose_config: FnEglChooseConfig,
        egl_get_config_attrib: FnEglGetConfigAttrib,
        egl_create_pbuffer_surface: FnEglCreatePbufferSurface,
        egl_create_window_surface: FnEglCreateWindowSurface,
        egl_destroy_surface: FnEglDestroySurface,
        egl_create_context: FnEglCreateContext,
        egl_destroy_context: FnEglDestroyContext,
        egl_make_current: FnEglMakeCurrent,
        egl_swap_buffers: FnEglSwapBuffers,
        egl_swap_interval: FnEglSwapInterval,
        egl_get_proc_address: FnEglGetProcAddress,
        egl_get_current_display: FnEglGetCurrentDisplay,
        pub gl_get_string: FnGlGetString,
        pub gl_get_error: FnGlGetError,
        pub gl_get_integerv: FnGlGetIntegerv,
        pub gl_viewport: FnGlViewport,
        pub gl_scissor: FnGlScissor,
        pub gl_clear_color: FnGlClearColor,
        pub gl_clear_depth: FnGlClearDepth,
        pub gl_clear_stencil: FnGlClearStencil,
        pub gl_clear: FnGlClear,
        pub gl_draw_arrays: FnGlDrawArrays,
        pub gl_draw_elements: FnGlDrawElements,
        pub gl_pixel_storei: FnGlPixelStorei,
        pub gl_read_pixels: FnGlReadPixels,
        pub gl_finish: FnGlFinish,
        pub gl_flush: FnGlFlush,
        pub gl_enable: FnGlEnable,
        pub gl_disable: FnGlDisable,
        pub gl_blend_func: FnGlBlendFunc,
        pub gl_color_mask: FnGlColorMask,
        pub gl_depth_func: FnGlDepthFunc,
        pub gl_depth_mask: FnGlDepthMask,
        pub gl_stencil_func: FnGlStencilFunc,
        pub gl_stencil_op: FnGlStencilOp,
        pub gl_stencil_mask: FnGlStencilMask,
        pub gl_cull_face: FnGlCullFace,
        pub gl_front_face: FnGlFrontFace,
        pub gl_polygon_mode: FnGlPolygonMode,
        pub gl_gen_textures: FnGlGenTextures,
        pub gl_delete_textures: FnGlDeleteTextures,
        pub gl_bind_texture: FnGlBindTexture,
        pub gl_tex_image_2d: FnGlTexImage2D,
        pub gl_tex_sub_image_2d: FnGlTexSubImage2D,
        pub gl_tex_parameteri: FnGlTexParameteri,
        pub gl_read_buffer: Option<FnGlReadBuffer>,
        pub gl_draw_buffer: Option<FnGlDrawBuffer>,
        pub gl_depth_range: Option<FnGlDepthRange>,
        pub gl_polygon_offset: Option<FnGlPolygonOffset>,
        pub gl_logic_op: Option<FnGlLogicOp>,
        pub gl_begin: Option<FnGlBegin>,
        pub gl_end: Option<FnGlEnd>,
        pub gl_color3f: Option<FnGlColor3f>,
        pub gl_vertex2f: Option<FnGlVertex2f>,
    }

    // SAFETY: Process-wide shared objects and immutable function pointers are safe across threads.
    unsafe impl Send for WglLib {}
    unsafe impl Sync for WglLib {}

    static WGL_LIB: OnceLock<Result<WglLib, String>> = OnceLock::new();

    fn lookup_gl_raw(
        egl_get_proc_address: FnEglGetProcAddress,
        gl_lib: Option<&libloading::Library>,
        name: &str,
    ) -> Option<Farproc> {
        let cname = CString::new(name).ok()?;
        let p = unsafe { egl_get_proc_address(cname.as_ptr()) };
        if !p.is_null() {
            return Some(p);
        }
        if let Some(lib) = gl_lib {
            if let Ok(sym) = unsafe { lib.get::<*const c_void>(cname.as_bytes_with_nul()) } {
                let raw = *sym as Farproc;
                if !raw.is_null() {
                    return Some(raw);
                }
            }
        }
        None
    }

    unsafe fn load_gl_sym<T>(
        egl_get_proc_address: FnEglGetProcAddress,
        gl_lib: Option<&libloading::Library>,
        name: &str,
    ) -> Result<T, String> {
        let p = lookup_gl_raw(egl_get_proc_address, gl_lib, name)
            .ok_or_else(|| format!("missing OpenGL entry point: {name}"))?;
        Ok(unsafe { std::mem::transmute_copy::<Farproc, T>(&p) })
    }

    unsafe fn try_load_gl_sym<T>(
        egl_get_proc_address: FnEglGetProcAddress,
        gl_lib: Option<&libloading::Library>,
        name: &str,
    ) -> Option<T> {
        let p = lookup_gl_raw(egl_get_proc_address, gl_lib, name)?;
        Some(unsafe { std::mem::transmute_copy::<Farproc, T>(&p) })
    }

    impl WglLib {
        pub fn get() -> Result<&'static Self, String> {
            match WGL_LIB.get_or_init(Self::load) {
                Ok(lib) => Ok(lib),
                Err(e) => Err(e.clone()),
            }
        }

        fn load() -> Result<Self, String> {
            // Note: do NOT overwrite MESA_LOADER_DRIVER_OVERRIDE / GALLIUM_DRIVER on Linux so
            // both native GPUs (e.g. NVIDIA RTX) and Ubuntu VM Mesa Zink work seamlessly.
            let (egl_lib, dll_path) = match unsafe { libloading::Library::new("libEGL.so.1") } {
                Ok(lib) => (lib, "libEGL.so.1".to_string()),
                Err(_) => {
                    let lib = unsafe { libloading::Library::new("libEGL.so") }
                        .map_err(|e| format!("failed to load libEGL.so.1 / libEGL.so: {e}"))?;
                    (lib, "libEGL.so".to_string())
                }
            };

            let gl_lib = unsafe {
                libloading::Library::new("libGL.so.1")
                    .or_else(|_| libloading::Library::new("libOpenGL.so.0"))
                    .or_else(|_| libloading::Library::new("libGL.so"))
                    .ok()
            };

            let egl_get_proc_address: FnEglGetProcAddress =
                unsafe { load_lib_sym(&egl_lib, b"eglGetProcAddress\0")? };
            let egl_get_platform_display = unsafe {
                try_load_lib_sym::<FnEglGetPlatformDisplay>(&egl_lib, b"eglGetPlatformDisplay\0")
                    .or_else(|| {
                        let p = egl_get_proc_address(c"eglGetPlatformDisplay".as_ptr());
                        if p.is_null() { None } else { Some(std::mem::transmute_copy(&p)) }
                    })
            };
            let egl_get_platform_display_ext = unsafe {
                try_load_lib_sym::<FnEglGetPlatformDisplayExt>(
                    &egl_lib,
                    b"eglGetPlatformDisplayEXT\0",
                )
                .or_else(|| {
                    let p = egl_get_proc_address(c"eglGetPlatformDisplayEXT".as_ptr());
                    if p.is_null() { None } else { Some(std::mem::transmute_copy(&p)) }
                })
            };

            let gl_ref = gl_lib.as_ref();
            Ok(Self {
                egl_get_error: unsafe { load_lib_sym(&egl_lib, b"eglGetError\0")? },
                egl_get_display: unsafe { load_lib_sym(&egl_lib, b"eglGetDisplay\0")? },
                egl_get_platform_display,
                egl_get_platform_display_ext,
                egl_initialize: unsafe { load_lib_sym(&egl_lib, b"eglInitialize\0")? },
                egl_terminate: unsafe { load_lib_sym(&egl_lib, b"eglTerminate\0")? },
                egl_bind_api: unsafe { load_lib_sym(&egl_lib, b"eglBindAPI\0")? },
                egl_choose_config: unsafe { load_lib_sym(&egl_lib, b"eglChooseConfig\0")? },
                egl_get_config_attrib: unsafe { load_lib_sym(&egl_lib, b"eglGetConfigAttrib\0")? },
                egl_create_pbuffer_surface: unsafe {
                    load_lib_sym(&egl_lib, b"eglCreatePbufferSurface\0")?
                },
                egl_create_window_surface: unsafe {
                    load_lib_sym(&egl_lib, b"eglCreateWindowSurface\0")?
                },
                egl_destroy_surface: unsafe { load_lib_sym(&egl_lib, b"eglDestroySurface\0")? },
                egl_create_context: unsafe { load_lib_sym(&egl_lib, b"eglCreateContext\0")? },
                egl_destroy_context: unsafe { load_lib_sym(&egl_lib, b"eglDestroyContext\0")? },
                egl_make_current: unsafe { load_lib_sym(&egl_lib, b"eglMakeCurrent\0")? },
                egl_swap_buffers: unsafe { load_lib_sym(&egl_lib, b"eglSwapBuffers\0")? },
                egl_swap_interval: unsafe { load_lib_sym(&egl_lib, b"eglSwapInterval\0")? },
                egl_get_proc_address,
                egl_get_current_display: unsafe {
                    load_lib_sym(&egl_lib, b"eglGetCurrentDisplay\0")?
                },
                gl_get_string: unsafe { load_gl_sym(egl_get_proc_address, gl_ref, "glGetString")? },
                gl_get_error: unsafe { load_gl_sym(egl_get_proc_address, gl_ref, "glGetError")? },
                gl_get_integerv: unsafe {
                    load_gl_sym(egl_get_proc_address, gl_ref, "glGetIntegerv")?
                },
                gl_viewport: unsafe { load_gl_sym(egl_get_proc_address, gl_ref, "glViewport")? },
                gl_scissor: unsafe { load_gl_sym(egl_get_proc_address, gl_ref, "glScissor")? },
                gl_clear_color: unsafe {
                    load_gl_sym(egl_get_proc_address, gl_ref, "glClearColor")?
                },
                gl_clear_depth: unsafe {
                    load_gl_sym(egl_get_proc_address, gl_ref, "glClearDepth")?
                },
                gl_clear_stencil: unsafe {
                    load_gl_sym(egl_get_proc_address, gl_ref, "glClearStencil")?
                },
                gl_clear: unsafe { load_gl_sym(egl_get_proc_address, gl_ref, "glClear")? },
                gl_draw_arrays: unsafe {
                    load_gl_sym(egl_get_proc_address, gl_ref, "glDrawArrays")?
                },
                gl_draw_elements: unsafe {
                    load_gl_sym(egl_get_proc_address, gl_ref, "glDrawElements")?
                },
                gl_pixel_storei: unsafe {
                    load_gl_sym(egl_get_proc_address, gl_ref, "glPixelStorei")?
                },
                gl_read_pixels: unsafe {
                    load_gl_sym(egl_get_proc_address, gl_ref, "glReadPixels")?
                },
                gl_finish: unsafe { load_gl_sym(egl_get_proc_address, gl_ref, "glFinish")? },
                gl_flush: unsafe { load_gl_sym(egl_get_proc_address, gl_ref, "glFlush")? },
                gl_enable: unsafe { load_gl_sym(egl_get_proc_address, gl_ref, "glEnable")? },
                gl_disable: unsafe { load_gl_sym(egl_get_proc_address, gl_ref, "glDisable")? },
                gl_blend_func: unsafe {
                    load_gl_sym(egl_get_proc_address, gl_ref, "glBlendFunc")?
                },
                gl_color_mask: unsafe {
                    load_gl_sym(egl_get_proc_address, gl_ref, "glColorMask")?
                },
                gl_depth_func: unsafe {
                    load_gl_sym(egl_get_proc_address, gl_ref, "glDepthFunc")?
                },
                gl_depth_mask: unsafe {
                    load_gl_sym(egl_get_proc_address, gl_ref, "glDepthMask")?
                },
                gl_stencil_func: unsafe {
                    load_gl_sym(egl_get_proc_address, gl_ref, "glStencilFunc")?
                },
                gl_stencil_op: unsafe {
                    load_gl_sym(egl_get_proc_address, gl_ref, "glStencilOp")?
                },
                gl_stencil_mask: unsafe {
                    load_gl_sym(egl_get_proc_address, gl_ref, "glStencilMask")?
                },
                gl_cull_face: unsafe { load_gl_sym(egl_get_proc_address, gl_ref, "glCullFace")? },
                gl_front_face: unsafe {
                    load_gl_sym(egl_get_proc_address, gl_ref, "glFrontFace")?
                },
                gl_polygon_mode: unsafe {
                    load_gl_sym(egl_get_proc_address, gl_ref, "glPolygonMode")?
                },
                gl_gen_textures: unsafe {
                    load_gl_sym(egl_get_proc_address, gl_ref, "glGenTextures")?
                },
                gl_delete_textures: unsafe {
                    load_gl_sym(egl_get_proc_address, gl_ref, "glDeleteTextures")?
                },
                gl_bind_texture: unsafe {
                    load_gl_sym(egl_get_proc_address, gl_ref, "glBindTexture")?
                },
                gl_tex_image_2d: unsafe {
                    load_gl_sym(egl_get_proc_address, gl_ref, "glTexImage2D")?
                },
                gl_tex_sub_image_2d: unsafe {
                    load_gl_sym(egl_get_proc_address, gl_ref, "glTexSubImage2D")?
                },
                gl_tex_parameteri: unsafe {
                    load_gl_sym(egl_get_proc_address, gl_ref, "glTexParameteri")?
                },
                gl_read_buffer: unsafe {
                    try_load_gl_sym(egl_get_proc_address, gl_ref, "glReadBuffer")
                },
                gl_draw_buffer: unsafe {
                    try_load_gl_sym(egl_get_proc_address, gl_ref, "glDrawBuffer")
                },
                gl_depth_range: unsafe {
                    try_load_gl_sym(egl_get_proc_address, gl_ref, "glDepthRange")
                },
                gl_polygon_offset: unsafe {
                    try_load_gl_sym(egl_get_proc_address, gl_ref, "glPolygonOffset")
                },
                gl_logic_op: unsafe { try_load_gl_sym(egl_get_proc_address, gl_ref, "glLogicOp") },
                gl_begin: unsafe { try_load_gl_sym(egl_get_proc_address, gl_ref, "glBegin") },
                gl_end: unsafe { try_load_gl_sym(egl_get_proc_address, gl_ref, "glEnd") },
                gl_color3f: unsafe { try_load_gl_sym(egl_get_proc_address, gl_ref, "glColor3f") },
                gl_vertex2f: unsafe { try_load_gl_sym(egl_get_proc_address, gl_ref, "glVertex2f") },
                _egl_lib: egl_lib,
                gl_lib,
                dll_path,
                is_mesa_standalone: false,
                offscreen_display: OnceLock::new(),
            })
        }

        fn egl_platform_display(&self, platform: EglEnum, native_dpy: *mut c_void) -> EglDisplay {
            if let Some(f) = self.egl_get_platform_display {
                let d = unsafe { f(platform, native_dpy, ptr::null()) };
                if !d.is_null() {
                    return d;
                }
            }
            if let Some(f) = self.egl_get_platform_display_ext {
                let d = unsafe { f(platform, native_dpy, ptr::null()) };
                if !d.is_null() {
                    return d;
                }
            }
            ptr::null_mut()
        }

        fn get_offscreen_display(&self) -> Result<EglDisplay, String> {
            let res = self.offscreen_display.get_or_init(|| {
                let mut maj: EglInt = 0;
                let mut min: EglInt = 0;

                // 1. Prefer EGL_PLATFORM_SURFACELESS_MESA (works both headlessly and under desktop).
                let surfaceless = self.egl_platform_display(
                    EGL_PLATFORM_SURFACELESS_MESA,
                    ptr::null_mut(),
                );
                if !surfaceless.is_null()
                    && unsafe { (self.egl_initialize)(surfaceless, &mut maj, &mut min) } != EGL_FALSE
                {
                    return Ok(surfaceless as usize);
                }

                // 2. Fallback to EGL_DEFAULT_DISPLAY.
                let def = unsafe { (self.egl_get_display)(ptr::null_mut()) };
                if !def.is_null()
                    && unsafe { (self.egl_initialize)(def, &mut maj, &mut min) } != EGL_FALSE
                {
                    return Ok(def as usize);
                }

                let err = unsafe { (self.egl_get_error)() };
                Err(format!(
                    "EGL offscreen display initialization failed (eglGetError=0x{err:04X})"
                ))
            });
            match res {
                Ok(addr) => Ok(*addr as EglDisplay),
                Err(e) => Err(e.clone()),
            }
        }

        pub fn get_proc_raw(&self, name: &str) -> Option<Farproc> {
            lookup_gl_raw(self.egl_get_proc_address, self.gl_lib.as_ref(), name)
        }

        pub unsafe fn get_proc<T>(&self, name: &str) -> Result<T, String> {
            let p = self
                .get_proc_raw(name)
                .ok_or_else(|| format!("missing OpenGL entry point: {name}"))?;
            Ok(unsafe { std::mem::transmute_copy::<Farproc, T>(&p) })
        }

        pub unsafe fn try_get_proc<T>(&self, name: &str) -> Option<T> {
            let p = self.get_proc_raw(name)?;
            Some(unsafe { std::mem::transmute_copy::<Farproc, T>(&p) })
        }

        pub fn query_gl_string(&self, name: GLenum) -> String {
            let ptr = unsafe { (self.gl_get_string)(name) };
            if ptr.is_null() {
                String::new()
            } else {
                unsafe { CStr::from_ptr(ptr as *const c_char) }
                    .to_string_lossy()
                    .into_owned()
            }
        }

        pub fn drain_gl_errors(&self) -> Option<GLenum> {
            let mut first = None;
            for _ in 0..32 {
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

        pub fn unbind_current(&self) {
            let dpy = unsafe { (self.egl_get_current_display)() };
            if !dpy.is_null() {
                unsafe {
                    (self.egl_make_current)(dpy, ptr::null_mut(), ptr::null_mut(), ptr::null_mut());
                }
            }
        }
    }

    /// Secondary EGL context sharing object namespace with the primary `GlContext`.
    /// Owns its own pbuffer (or surfaceless) surface so it can be bound concurrently on
    /// another OS thread without `EGL_BAD_ACCESS`.
    pub struct SharedWglContext {
        wgl: &'static WglLib,
        egl_display: EglDisplay,
        egl_surface: EglSurface,
        egl_ctx: EglContext,
    }

    impl SharedWglContext {
        pub fn make_current(&self) -> Result<(), String> {
            if unsafe {
                (self.wgl.egl_make_current)(
                    self.egl_display,
                    self.egl_surface,
                    self.egl_surface,
                    self.egl_ctx,
                )
            } == EGL_FALSE
            {
                let err = unsafe { (self.wgl.egl_get_error)() };
                Err(format!("eglMakeCurrent(shared) failed (err=0x{err:04X})"))
            } else {
                Ok(())
            }
        }

        pub fn thread_token(&self) -> SharedCtxThreadToken {
            SharedCtxThreadToken {
                wgl: self.wgl,
                egl_display: self.egl_display as usize,
                egl_surface: self.egl_surface as usize,
                egl_ctx: self.egl_ctx as usize,
            }
        }
    }

    impl Drop for SharedWglContext {
        fn drop(&mut self) {
            unsafe {
                if !self.egl_ctx.is_null() {
                    (self.wgl.egl_destroy_context)(self.egl_display, self.egl_ctx);
                    self.egl_ctx = ptr::null_mut();
                }
                if !self.egl_surface.is_null() {
                    (self.wgl.egl_destroy_surface)(self.egl_display, self.egl_surface);
                    self.egl_surface = ptr::null_mut();
                }
            }
        }
    }

    pub struct SharedCtxThreadToken {
        wgl: &'static WglLib,
        egl_display: usize,
        egl_surface: usize,
        egl_ctx: usize,
    }

    pub struct WorkerCtxGuard {
        wgl: &'static WglLib,
        egl_display: EglDisplay,
    }

    impl SharedCtxThreadToken {
        pub fn bind_current(self) -> Result<WorkerCtxGuard, String> {
            let dpy = self.egl_display as EglDisplay;
            let surf = self.egl_surface as EglSurface;
            let ctx = self.egl_ctx as EglContext;
            if unsafe { (self.wgl.egl_bind_api)(EGL_OPENGL_API) } == EGL_FALSE {
                let err = unsafe { (self.wgl.egl_get_error)() };
                return Err(format!("eglBindAPI(OPENGL) on worker thread failed (0x{err:04X})"));
            }
            if unsafe { (self.wgl.egl_make_current)(dpy, surf, surf, ctx) } == EGL_FALSE {
                let err = unsafe { (self.wgl.egl_get_error)() };
                return Err(format!("eglMakeCurrent on worker thread failed (0x{err:04X})"));
            }
            Ok(WorkerCtxGuard {
                wgl: self.wgl,
                egl_display: dpy,
            })
        }
    }

    impl Drop for WorkerCtxGuard {
        fn drop(&mut self) {
            unsafe {
                (self.wgl.egl_make_current)(
                    self.egl_display,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                );
            }
        }
    }

    fn choose_egl_config(
        wgl: &WglLib,
        dpy: EglDisplay,
        surface_bit: EglInt,
        preferred_visual: Option<c_ulong>,
    ) -> Option<EglConfig> {
        let attempts: &[&[EglInt]] = &[
            &[
                EGL_SURFACE_TYPE, surface_bit,
                EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
                EGL_RED_SIZE, 8,
                EGL_GREEN_SIZE, 8,
                EGL_BLUE_SIZE, 8,
                EGL_ALPHA_SIZE, 8,
                EGL_DEPTH_SIZE, 24,
                EGL_STENCIL_SIZE, 8,
                EGL_NONE,
            ],
            &[
                EGL_SURFACE_TYPE, surface_bit,
                EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
                EGL_RED_SIZE, 8,
                EGL_GREEN_SIZE, 8,
                EGL_BLUE_SIZE, 8,
                EGL_DEPTH_SIZE, 24,
                EGL_STENCIL_SIZE, 8,
                EGL_NONE,
            ],
            &[
                EGL_SURFACE_TYPE, surface_bit,
                EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
                EGL_RED_SIZE, 8,
                EGL_GREEN_SIZE, 8,
                EGL_BLUE_SIZE, 8,
                EGL_NONE,
            ],
            &[
                EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
                EGL_RED_SIZE, 8,
                EGL_GREEN_SIZE, 8,
                EGL_BLUE_SIZE, 8,
                EGL_NONE,
            ],
        ];

        let mut fallback: Option<EglConfig> = None;
        for attribs in attempts {
            let mut configs = [ptr::null_mut::<c_void>(); 64];
            let mut num: EglInt = 0;
            let ok = unsafe {
                (wgl.egl_choose_config)(
                    dpy,
                    attribs.as_ptr(),
                    configs.as_mut_ptr(),
                    configs.len() as EglInt,
                    &mut num,
                )
            };
            if ok != EGL_FALSE && num > 0 {
                let slice = &configs[..(num as usize).min(configs.len())];
                if fallback.is_none() {
                    fallback = Some(slice[0]);
                }
                if let Some(target_vis) = preferred_visual {
                    for &cfg in slice {
                        let mut vid: EglInt = 0;
                        if unsafe {
                            (wgl.egl_get_config_attrib)(dpy, cfg, EGL_NATIVE_VISUAL_ID, &mut vid)
                        } != EGL_FALSE
                            && (vid as c_ulong) == target_vis
                        {
                            return Some(cfg);
                        }
                    }
                } else {
                    return Some(slice[0]);
                }
            }
        }
        fallback
    }

    struct CreatedEglContext {
        ctx: EglContext,
        profile: &'static str,
        attribs: (EglInt, EglInt, EglInt),
    }

    fn create_egl_gl_context(
        wgl: &WglLib,
        dpy: EglDisplay,
        cfg: EglConfig,
        share_ctx: EglContext,
    ) -> Result<CreatedEglContext, String> {
        let candidates: &[(EglInt, EglInt, EglInt, &str)] = &[
            (4, 6, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, "core-4.6"),
            (4, 5, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, "core-4.5"),
            (4, 3, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, "core-4.3"),
            (3, 3, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, "core-3.3"),
            (4, 6, EGL_CONTEXT_OPENGL_COMPATIBILITY_PROFILE_BIT, "compat-4.6"),
            (3, 3, EGL_CONTEXT_OPENGL_COMPATIBILITY_PROFILE_BIT, "compat-3.3"),
        ];
        for &(maj, min, mask, label) in candidates {
            let attribs = [
                EGL_CONTEXT_MAJOR_VERSION,
                maj,
                EGL_CONTEXT_MINOR_VERSION,
                min,
                EGL_CONTEXT_OPENGL_PROFILE_MASK,
                mask,
                EGL_NONE,
            ];
            let ctx = unsafe { (wgl.egl_create_context)(dpy, cfg, share_ctx, attribs.as_ptr()) };
            if !ctx.is_null() {
                return Ok(CreatedEglContext {
                    ctx,
                    profile: label,
                    attribs: (maj, min, mask),
                });
            }
        }
        let fallback_attribs = [EGL_NONE];
        let ctx =
            unsafe { (wgl.egl_create_context)(dpy, cfg, share_ctx, fallback_attribs.as_ptr()) };
        if !ctx.is_null() {
            return Ok(CreatedEglContext {
                ctx,
                profile: "egl-default",
                attribs: (3, 3, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT),
            });
        }
        let err = unsafe { (wgl.egl_get_error)() };
        Err(format!("eglCreateContext(GL 4.6..3.3) failed (eglGetError=0x{err:04X})"))
    }

    /// Active Linux EGL OpenGL 4.6 Core context (either X11 windowed or headless pbuffer/surfaceless).
    pub struct GlContext {
        pub wgl: &'static WglLib,
        pub win: LinuxGlWindow,
        egl_display: EglDisplay,
        egl_config: EglConfig,
        egl_surface: EglSurface,
        egl_ctx: EglContext,
        owns_display: bool,
        windowed: bool,
        ctx_attribs: (EglInt, EglInt, EglInt),
        pub vendor: String,
        pub renderer: String,
        pub version_str: String,
        pub glsl_version: String,
        pub version: GlVersion,
        pub profile: &'static str,
    }

    impl GlContext {
        /// Create an offscreen EGL context (pbuffer or surfaceless) for fixture tests.
        pub fn create_offscreen(
            _title: &str,
            width: u32,
            height: u32,
            wd: &WatchdogHandle,
        ) -> Result<Self, String> {
            wd.beat("load_egl", 0);
            let wgl = WglLib::get()?;
            Self::create_headless_with(wgl, width, height, wd)
        }

        /// Create a windowed X11+EGL context if `DISPLAY` is set and X11 loads;
        /// otherwise fall back cleanly to an offscreen EGL pbuffer/surfaceless context.
        pub fn create(
            title: &str,
            width: u32,
            height: u32,
            _fullscreen: bool,
            wd: &WatchdogHandle,
        ) -> Result<Self, String> {
            wd.beat("load_egl", 0);
            let wgl = WglLib::get()?;

            if let Ok(xwin) = LinuxGlWindow::try_x11(title, width, height) {
                match Self::create_x11_with(wgl, xwin, wd) {
                    Ok(ctx) => return Ok(ctx),
                    Err(_) => {
                        // Fall back cleanly to headless EGL if X11 EGL surface init fails.
                    }
                }
            }
            Self::create_headless_with(wgl, width, height, wd)
        }

        fn create_x11_with(
            wgl: &'static WglLib,
            win: LinuxGlWindow,
            wd: &WatchdogHandle,
        ) -> Result<Self, String> {
            wd.beat("init_egl_x11", 0);
            let mut dpy = wgl.egl_platform_display(EGL_PLATFORM_X11_KHR, win.x_dpy);
            if dpy.is_null() {
                dpy = unsafe { (wgl.egl_get_display)(win.x_dpy) };
            }
            if dpy.is_null() {
                return Err("eglGetPlatformDisplay(X11) returned EGL_NO_DISPLAY".to_string());
            }
            let mut maj: EglInt = 0;
            let mut min: EglInt = 0;
            if unsafe { (wgl.egl_initialize)(dpy, &mut maj, &mut min) } == EGL_FALSE {
                let err = unsafe { (wgl.egl_get_error)() };
                return Err(format!("eglInitialize(X11) failed (0x{err:04X})"));
            }
            if unsafe { (wgl.egl_bind_api)(EGL_OPENGL_API) } == EGL_FALSE {
                let err = unsafe { (wgl.egl_get_error)() };
                unsafe { (wgl.egl_terminate)(dpy); }
                return Err(format!("eglBindAPI(OPENGL) failed (0x{err:04X})"));
            }
            let Some(cfg) = choose_egl_config(wgl, dpy, EGL_WINDOW_BIT, win.default_visual_id) else {
                unsafe { (wgl.egl_terminate)(dpy); }
                return Err("eglChooseConfig(EGL_WINDOW_BIT) found no matching config".to_string());
            };
            let surf = unsafe {
                (wgl.egl_create_window_surface)(dpy, cfg, win.x_win as EglNativeWindowType, ptr::null())
            };
            if surf.is_null() {
                let err = unsafe { (wgl.egl_get_error)() };
                unsafe { (wgl.egl_terminate)(dpy); }
                return Err(format!("eglCreateWindowSurface failed (0x{err:04X})"));
            }
            let CreatedEglContext {
                ctx,
                profile,
                attribs: ctx_attribs,
            } = match create_egl_gl_context(wgl, dpy, cfg, ptr::null_mut()) {
                Ok(v) => v,
                Err(e) => {
                    unsafe {
                        (wgl.egl_destroy_surface)(dpy, surf);
                        (wgl.egl_terminate)(dpy);
                    }
                    return Err(e);
                }
            };
            if unsafe { (wgl.egl_make_current)(dpy, surf, surf, ctx) } == EGL_FALSE {
                let err = unsafe { (wgl.egl_get_error)() };
                unsafe {
                    (wgl.egl_destroy_context)(dpy, ctx);
                    (wgl.egl_destroy_surface)(dpy, surf);
                    (wgl.egl_terminate)(dpy);
                }
                return Err(format!("eglMakeCurrent(X11) failed (0x{err:04X})"));
            }
            Ok(Self::finish_init(
                wgl, win, dpy, cfg, surf, ctx, true, true, profile, ctx_attribs, wd,
            ))
        }

        fn create_headless_with(
            wgl: &'static WglLib,
            width: u32,
            height: u32,
            wd: &WatchdogHandle,
        ) -> Result<Self, String> {
            wd.beat("init_egl_headless", 0);
            let dpy = wgl.get_offscreen_display()?;
            if unsafe { (wgl.egl_bind_api)(EGL_OPENGL_API) } == EGL_FALSE {
                let err = unsafe { (wgl.egl_get_error)() };
                return Err(format!("eglBindAPI(EGL_OPENGL_API) failed (0x{err:04X})"));
            }
            let cfg = choose_egl_config(wgl, dpy, EGL_PBUFFER_BIT, None)
                .ok_or_else(|| "eglChooseConfig(EGL_OPENGL_BIT) returned no configs".to_string())?;

            let pbuf_attribs = [
                EGL_WIDTH,
                width.max(1) as EglInt,
                EGL_HEIGHT,
                height.max(1) as EglInt,
                EGL_NONE,
            ];
            // Pbuffer surface is preferred; EGL_NO_SURFACE (surfaceless) is valid fallback.
            let surf = unsafe { (wgl.egl_create_pbuffer_surface)(dpy, cfg, pbuf_attribs.as_ptr()) };

            let CreatedEglContext {
                ctx,
                profile,
                attribs: ctx_attribs,
            } = match create_egl_gl_context(wgl, dpy, cfg, ptr::null_mut()) {
                Ok(v) => v,
                Err(e) => {
                    if !surf.is_null() {
                        unsafe { (wgl.egl_destroy_surface)(dpy, surf); }
                    }
                    return Err(e);
                }
            };
            if unsafe { (wgl.egl_make_current)(dpy, surf, surf, ctx) } == EGL_FALSE {
                // Retry surfaceless if pbuffer binding failed.
                if !surf.is_null() {
                    unsafe { (wgl.egl_destroy_surface)(dpy, surf); }
                    if unsafe { (wgl.egl_make_current)(dpy, ptr::null_mut(), ptr::null_mut(), ctx) }
                        != EGL_FALSE
                    {
                        return Ok(Self::finish_init(
                            wgl,
                            LinuxGlWindow::offscreen(width, height),
                            dpy,
                            cfg,
                            ptr::null_mut(),
                            ctx,
                            false,
                            false,
                            profile,
                            ctx_attribs,
                            wd,
                        ));
                    }
                }
                let err = unsafe { (wgl.egl_get_error)() };
                unsafe { (wgl.egl_destroy_context)(dpy, ctx); }
                return Err(format!("eglMakeCurrent(headless) failed (0x{err:04X})"));
            }
            Ok(Self::finish_init(
                wgl,
                LinuxGlWindow::offscreen(width, height),
                dpy,
                cfg,
                surf,
                ctx,
                false,
                false,
                profile,
                ctx_attribs,
                wd,
            ))
        }

        #[allow(clippy::too_many_arguments)]
        fn finish_init(
            wgl: &'static WglLib,
            win: LinuxGlWindow,
            egl_display: EglDisplay,
            egl_config: EglConfig,
            egl_surface: EglSurface,
            egl_ctx: EglContext,
            owns_display: bool,
            windowed: bool,
            profile: &'static str,
            ctx_attribs: (EglInt, EglInt, EglInt),
            wd: &WatchdogHandle,
        ) -> Self {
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
            let _ = wgl.drain_gl_errors();

            Self {
                wgl,
                win,
                egl_display,
                egl_config,
                egl_surface,
                egl_ctx,
                owns_display,
                windowed,
                ctx_attribs,
                vendor,
                renderer,
                version_str,
                glsl_version,
                version,
                profile,
            }
        }

        pub fn create_shared_context(&self) -> Result<SharedWglContext, String> {
            let (maj, min, mask) = self.ctx_attribs;
            let attribs = [
                EGL_CONTEXT_MAJOR_VERSION,
                maj,
                EGL_CONTEXT_MINOR_VERSION,
                min,
                EGL_CONTEXT_OPENGL_PROFILE_MASK,
                mask,
                EGL_NONE,
            ];
            let shared = unsafe {
                (self.wgl.egl_create_context)(
                    self.egl_display,
                    self.egl_config,
                    self.egl_ctx,
                    attribs.as_ptr(),
                )
            };
            if shared.is_null() {
                let err = unsafe { (self.wgl.egl_get_error)() };
                return Err(format!(
                    "eglCreateContext(shared GL {maj}.{min}) failed (err=0x{err:04X})"
                ));
            }
            // Give the shared context its own 64x64 pbuffer (or EGL_NO_SURFACE if surfaceless)
            // so Thread 2 can bind it concurrently while Thread 1 keeps `self` current.
            let surf = if !self.egl_surface.is_null() {
                let pbuf_attribs = [EGL_WIDTH, 64, EGL_HEIGHT, 64, EGL_NONE];
                unsafe {
                    (self.wgl.egl_create_pbuffer_surface)(
                        self.egl_display,
                        self.egl_config,
                        pbuf_attribs.as_ptr(),
                    )
                }
            } else {
                ptr::null_mut()
            };
            Ok(SharedWglContext {
                wgl: self.wgl,
                egl_display: self.egl_display,
                egl_surface: surf,
                egl_ctx: shared,
            })
        }

        pub fn make_current(&self) -> Result<(), String> {
            if unsafe {
                (self.wgl.egl_make_current)(
                    self.egl_display,
                    self.egl_surface,
                    self.egl_surface,
                    self.egl_ctx,
                )
            } == EGL_FALSE
            {
                let err = unsafe { (self.wgl.egl_get_error)() };
                Err(format!("eglMakeCurrent failed (err=0x{err:04X})"))
            } else {
                Ok(())
            }
        }

        pub fn is_windowed(&self) -> bool {
            self.windowed
        }

        pub fn has_default_framebuffer(&self) -> bool {
            !self.egl_surface.is_null()
        }

        pub fn has_swap_interval(&self) -> bool {
            self.windowed
        }

        pub fn set_swap_interval(&self, interval: i32) -> Option<bool> {
            if !self.windowed {
                return None;
            }
            Some(unsafe { (self.wgl.egl_swap_interval)(self.egl_display, interval) != EGL_FALSE })
        }

        pub fn swap_buffers(&self) -> Result<(), String> {
            if self.windowed && !self.egl_surface.is_null() {
                if unsafe { (self.wgl.egl_swap_buffers)(self.egl_display, self.egl_surface) }
                    == EGL_FALSE
                {
                    let err = unsafe { (self.wgl.egl_get_error)() };
                    return Err(format!("eglSwapBuffers failed (err=0x{err:04X})"));
                }
            } else {
                unsafe { (self.wgl.gl_flush)(); }
            }
            Ok(())
        }
    }

    impl Drop for GlContext {
        fn drop(&mut self) {
            unsafe {
                (self.wgl.egl_make_current)(
                    self.egl_display,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                );
                if !self.egl_ctx.is_null() {
                    (self.wgl.egl_destroy_context)(self.egl_display, self.egl_ctx);
                    self.egl_ctx = ptr::null_mut();
                }
                if !self.egl_surface.is_null() {
                    (self.wgl.egl_destroy_surface)(self.egl_display, self.egl_surface);
                    self.egl_surface = ptr::null_mut();
                }
                if self.owns_display && !self.egl_display.is_null() {
                    (self.wgl.egl_terminate)(self.egl_display);
                    self.egl_display = ptr::null_mut();
                }
            }
        }
    }
} // mod platform (linux)

pub use platform::{GlContext, WglLib};

/// Complete GL 3.3 - 4.6 loaded function pointer table.
pub struct GlProcs {
    pub active_texture: FnGlActiveTexture,
    pub blend_equation: FnGlBlendEquation,
    pub tex_image_3d: FnGlTexImage3D,
    pub tex_sub_image_3d: FnGlTexSubImage3D,
    pub generate_mipmap: FnGlGenerateMipmap,

    pub create_shader: FnGlCreateShader,
    pub shader_source: FnGlShaderSource,
    pub compile_shader: FnGlCompileShader,
    pub get_shaderiv: FnGlGetShaderiv,
    pub get_shader_info_log: FnGlGetShaderInfoLog,
    pub delete_shader: FnGlDeleteShader,
    pub create_program: FnGlCreateProgram,
    pub attach_shader: FnGlAttachShader,
    pub link_program: FnGlLinkProgram,
    pub get_programiv: FnGlGetProgramiv,
    pub get_program_info_log: FnGlGetProgramInfoLog,
    pub use_program: FnGlUseProgram,
    pub delete_program: FnGlDeleteProgram,
    pub get_uniform_location: FnGlGetUniformLocation,
    pub uniform1i: FnGlUniform1i,
    pub uniform1ui: FnGlUniform1ui,
    pub uniform1f: FnGlUniform1f,
    pub uniform2f: FnGlUniform2f,
    pub uniform3f: FnGlUniform3f,
    pub uniform4f: FnGlUniform4f,
    pub uniform4ui: FnGlUniform4ui,
    pub get_uniform_block_index: FnGlGetUniformBlockIndex,
    pub uniform_block_binding: FnGlUniformBlockBinding,

    pub gen_vertex_arrays: FnGlGenVertexArrays,
    pub bind_vertex_array: FnGlBindVertexArray,
    pub delete_vertex_arrays: FnGlDeleteVertexArrays,
    pub gen_buffers: FnGlGenBuffers,
    pub bind_buffer: FnGlBindBuffer,
    pub buffer_data: FnGlBufferData,
    pub buffer_sub_data: FnGlBufferSubData,
    pub get_buffer_sub_data: FnGlGetBufferSubData,
    pub copy_buffer_sub_data: FnGlCopyBufferSubData,
    pub map_buffer_range: FnGlMapBufferRange,
    pub unmap_buffer: FnGlUnmapBuffer,
    pub delete_buffers: FnGlDeleteBuffers,
    pub bind_buffer_base: FnGlBindBufferBase,
    pub bind_buffer_range: FnGlBindBufferRange,

    pub enable_vertex_attrib_array: FnGlEnableVertexAttribArray,
    pub disable_vertex_attrib_array: FnGlDisableVertexAttribArray,
    pub vertex_attrib_pointer: FnGlVertexAttribPointer,
    pub vertex_attrib_divisor: FnGlVertexAttribDivisor,

    pub draw_arrays_instanced: FnGlDrawArraysInstanced,
    pub draw_elements_instanced: FnGlDrawElementsInstanced,
    pub draw_elements_base_vertex: FnGlDrawElementsBaseVertex,

    pub gen_framebuffers: FnGlGenFramebuffers,
    pub bind_framebuffer: FnGlBindFramebuffer,
    pub framebuffer_texture_2d: FnGlFramebufferTexture2D,
    pub framebuffer_renderbuffer: FnGlFramebufferRenderbuffer,
    pub check_framebuffer_status: FnGlCheckFramebufferStatus,
    pub delete_framebuffers: FnGlDeleteFramebuffers,
    pub draw_buffers: FnGlDrawBuffers,
    pub clear_bufferfv: FnGlClearBufferfv,
    pub clear_bufferuiv: FnGlClearBufferuiv,
    pub blit_framebuffer: FnGlBlitFramebuffer,

    pub gen_renderbuffers: FnGlGenRenderbuffers,
    pub bind_renderbuffer: FnGlBindRenderbuffer,
    pub renderbuffer_storage: FnGlRenderbufferStorage,
    pub renderbuffer_storage_multisample: FnGlRenderbufferStorageMultisample,
    pub delete_renderbuffers: FnGlDeleteRenderbuffers,

    pub gen_samplers: FnGlGenSamplers,
    pub delete_samplers: FnGlDeleteSamplers,
    pub bind_sampler: FnGlBindSampler,
    pub sampler_parameteri: FnGlSamplerParameteri,

    pub fence_sync: FnGlFenceSync,
    pub client_wait_sync: FnGlClientWaitSync,
    pub wait_sync: FnGlWaitSync,
    pub delete_sync: FnGlDeleteSync,

    pub gen_queries: FnGlGenQueries,
    pub delete_queries: FnGlDeleteQueries,
    pub begin_query: FnGlBeginQuery,
    pub end_query: FnGlEndQuery,
    pub query_counter: FnGlQueryCounter,
    pub get_query_objectuiv: FnGlGetQueryObjectuiv,
    pub get_query_objectui64v: FnGlGetQueryObjectui64v,

    pub transform_feedback_varyings: FnGlTransformFeedbackVaryings,
    pub begin_transform_feedback: FnGlBeginTransformFeedback,
    pub end_transform_feedback: FnGlEndTransformFeedback,

    // GL 4.2 / 4.3 / 4.4 optional entry points
    pub dispatch_compute: Option<FnGlDispatchCompute>,
    pub dispatch_compute_indirect: Option<FnGlDispatchComputeIndirect>,
    pub memory_barrier: Option<FnGlMemoryBarrier>,
    pub bind_image_texture: Option<FnGlBindImageTexture>,
    pub tex_storage_2d: Option<FnGlTexStorage2D>,
    pub tex_storage_3d: Option<FnGlTexStorage3D>,
    pub draw_arrays_indirect: Option<FnGlDrawArraysIndirect>,
    pub draw_elements_indirect: Option<FnGlDrawElementsIndirect>,
    pub multi_draw_arrays_indirect: Option<FnGlMultiDrawArraysIndirect>,
    pub multi_draw_elements_indirect: Option<FnGlMultiDrawElementsIndirect>,
    pub copy_image_sub_data: Option<FnGlCopyImageSubData>,
    pub clear_buffer_data: Option<FnGlClearBufferData>,
    pub clear_buffer_sub_data: Option<FnGlClearBufferSubData>,
    pub buffer_storage: Option<FnGlBufferStorage>,
    pub clear_tex_image: Option<FnGlClearTexImage>,

    // GL 4.0 - 4.6 / DSA / SSO / Compressed / Shadow / IndirectCount optional procs
    pub get_stringi: Option<FnGlGetStringi>,
    pub compressed_tex_image_2d: Option<FnGlCompressedTexImage2D>,
    pub compressed_tex_sub_image_2d: Option<FnGlCompressedTexSubImage2D>,
    pub patch_parameteri: Option<FnGlPatchParameteri>,
    pub clip_control: Option<FnGlClipControl>,
    pub provoking_vertex: Option<FnGlProvokingVertex>,
    pub framebuffer_texture: Option<FnGlFramebufferTexture>,
    pub framebuffer_texture_layer: Option<FnGlFramebufferTextureLayer>,
    pub viewport_indexedf: Option<FnGlViewportIndexedf>,
    pub enablei: Option<FnGlEnablei>,
    pub disablei: Option<FnGlDisablei>,
    pub blend_funci: Option<FnGlBlendFunci>,

    pub create_shader_programv: Option<FnGlCreateShaderProgramv>,
    pub gen_program_pipelines: Option<FnGlGenProgramPipelines>,
    pub create_program_pipelines: Option<FnGlCreateProgramPipelines>,
    pub delete_program_pipelines: Option<FnGlDeleteProgramPipelines>,
    pub bind_program_pipeline: Option<FnGlBindProgramPipeline>,
    pub use_program_stages: Option<FnGlUseProgramStages>,
    pub program_uniform4f: Option<FnGlProgramUniform4f>,
    pub program_uniform1f: Option<FnGlProgramUniform1f>,

    pub texture_view: Option<FnGlTextureView>,
    pub multi_draw_elements_indirect_count: Option<FnGlMultiDrawElementsIndirectCount>,

    // GL 4.5 Direct State Access (DSA)
    pub create_buffers: Option<FnGlCreateBuffers>,
    pub named_buffer_storage: Option<FnGlNamedBufferStorage>,
    pub named_buffer_sub_data: Option<FnGlNamedBufferSubData>,
    pub copy_named_buffer_sub_data: Option<FnGlCopyNamedBufferSubData>,
    pub get_named_buffer_sub_data: Option<FnGlGetNamedBufferSubData>,
    pub clear_named_buffer_data: Option<FnGlClearNamedBufferData>,
    pub clear_named_buffer_sub_data: Option<FnGlClearNamedBufferSubData>,
    pub map_named_buffer_range: Option<FnGlMapNamedBufferRange>,
    pub unmap_named_buffer: Option<FnGlUnmapNamedBuffer>,

    pub create_textures: Option<FnGlCreateTextures>,
    pub texture_storage_2d: Option<FnGlTextureStorage2D>,
    pub texture_sub_image_2d: Option<FnGlTextureSubImage2D>,
    pub texture_parameteri: Option<FnGlTextureParameteri>,
    pub generate_texture_mipmap: Option<FnGlGenerateTextureMipmap>,
    pub bind_texture_unit: Option<FnGlBindTextureUnit>,

    pub create_framebuffers: Option<FnGlCreateFramebuffers>,
    pub named_framebuffer_texture: Option<FnGlNamedFramebufferTexture>,
    pub named_framebuffer_draw_buffer: Option<FnGlNamedFramebufferDrawBuffer>,
    pub named_framebuffer_read_buffer: Option<FnGlNamedFramebufferReadBuffer>,
    pub check_named_framebuffer_status: Option<FnGlCheckNamedFramebufferStatus>,
    pub clear_named_framebufferfv: Option<FnGlClearNamedFramebufferfv>,
    pub blit_named_framebuffer: Option<FnGlBlitNamedFramebuffer>,

    pub create_vertex_arrays: Option<FnGlCreateVertexArrays>,
    pub vertex_array_vertex_buffer: Option<FnGlVertexArrayVertexBuffer>,
    pub vertex_array_element_buffer: Option<FnGlVertexArrayElementBuffer>,
    pub enable_vertex_array_attrib: Option<FnGlEnableVertexArrayAttrib>,
    pub vertex_array_attrib_format: Option<FnGlVertexArrayAttribFormat>,
    pub vertex_array_attrib_binding: Option<FnGlVertexArrayAttribBinding>,
    pub vertex_array_binding_divisor: Option<FnGlVertexArrayBindingDivisor>,
}

impl GlProcs {
    pub fn load(wgl: &WglLib) -> Result<Self, String> {
        unsafe {
            Ok(Self {
                active_texture: wgl.get_proc("glActiveTexture")?,
                blend_equation: wgl.get_proc("glBlendEquation")?,
                tex_image_3d: wgl.get_proc("glTexImage3D")?,
                tex_sub_image_3d: wgl.get_proc("glTexSubImage3D")?,
                generate_mipmap: wgl.get_proc("glGenerateMipmap")?,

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
                uniform1i: wgl.get_proc("glUniform1i")?,
                uniform1ui: wgl.get_proc("glUniform1ui")?,
                uniform1f: wgl.get_proc("glUniform1f")?,
                uniform2f: wgl.get_proc("glUniform2f")?,
                uniform3f: wgl.get_proc("glUniform3f")?,
                uniform4f: wgl.get_proc("glUniform4f")?,
                uniform4ui: wgl.get_proc("glUniform4ui")?,
                get_uniform_block_index: wgl.get_proc("glGetUniformBlockIndex")?,
                uniform_block_binding: wgl.get_proc("glUniformBlockBinding")?,

                gen_vertex_arrays: wgl.get_proc("glGenVertexArrays")?,
                bind_vertex_array: wgl.get_proc("glBindVertexArray")?,
                delete_vertex_arrays: wgl.get_proc("glDeleteVertexArrays")?,
                gen_buffers: wgl.get_proc("glGenBuffers")?,
                bind_buffer: wgl.get_proc("glBindBuffer")?,
                buffer_data: wgl.get_proc("glBufferData")?,
                buffer_sub_data: wgl.get_proc("glBufferSubData")?,
                get_buffer_sub_data: wgl.get_proc("glGetBufferSubData")?,
                copy_buffer_sub_data: wgl.get_proc("glCopyBufferSubData")?,
                map_buffer_range: wgl.get_proc("glMapBufferRange")?,
                unmap_buffer: wgl.get_proc("glUnmapBuffer")?,
                delete_buffers: wgl.get_proc("glDeleteBuffers")?,
                bind_buffer_base: wgl.get_proc("glBindBufferBase")?,
                bind_buffer_range: wgl.get_proc("glBindBufferRange")?,

                enable_vertex_attrib_array: wgl.get_proc("glEnableVertexAttribArray")?,
                disable_vertex_attrib_array: wgl.get_proc("glDisableVertexAttribArray")?,
                vertex_attrib_pointer: wgl.get_proc("glVertexAttribPointer")?,
                vertex_attrib_divisor: wgl.get_proc("glVertexAttribDivisor")?,

                draw_arrays_instanced: wgl.get_proc("glDrawArraysInstanced")?,
                draw_elements_instanced: wgl.get_proc("glDrawElementsInstanced")?,
                draw_elements_base_vertex: wgl.get_proc("glDrawElementsBaseVertex")?,

                gen_framebuffers: wgl.get_proc("glGenFramebuffers")?,
                bind_framebuffer: wgl.get_proc("glBindFramebuffer")?,
                framebuffer_texture_2d: wgl.get_proc("glFramebufferTexture2D")?,
                framebuffer_renderbuffer: wgl.get_proc("glFramebufferRenderbuffer")?,
                check_framebuffer_status: wgl.get_proc("glCheckFramebufferStatus")?,
                delete_framebuffers: wgl.get_proc("glDeleteFramebuffers")?,
                draw_buffers: wgl.get_proc("glDrawBuffers")?,
                clear_bufferfv: wgl.get_proc("glClearBufferfv")?,
                clear_bufferuiv: wgl.get_proc("glClearBufferuiv")?,
                blit_framebuffer: wgl.get_proc("glBlitFramebuffer")?,

                gen_renderbuffers: wgl.get_proc("glGenRenderbuffers")?,
                bind_renderbuffer: wgl.get_proc("glBindRenderbuffer")?,
                renderbuffer_storage: wgl.get_proc("glRenderbufferStorage")?,
                renderbuffer_storage_multisample: wgl
                    .get_proc("glRenderbufferStorageMultisample")?,
                delete_renderbuffers: wgl.get_proc("glDeleteRenderbuffers")?,

                gen_samplers: wgl.get_proc("glGenSamplers")?,
                delete_samplers: wgl.get_proc("glDeleteSamplers")?,
                bind_sampler: wgl.get_proc("glBindSampler")?,
                sampler_parameteri: wgl.get_proc("glSamplerParameteri")?,

                fence_sync: wgl.get_proc("glFenceSync")?,
                client_wait_sync: wgl.get_proc("glClientWaitSync")?,
                wait_sync: wgl.get_proc("glWaitSync")?,
                delete_sync: wgl.get_proc("glDeleteSync")?,

                gen_queries: wgl.get_proc("glGenQueries")?,
                delete_queries: wgl.get_proc("glDeleteQueries")?,
                begin_query: wgl.get_proc("glBeginQuery")?,
                end_query: wgl.get_proc("glEndQuery")?,
                query_counter: wgl.get_proc("glQueryCounter")?,
                get_query_objectuiv: wgl.get_proc("glGetQueryObjectuiv")?,
                get_query_objectui64v: wgl.get_proc("glGetQueryObjectui64v")?,

                transform_feedback_varyings: wgl.get_proc("glTransformFeedbackVaryings")?,
                begin_transform_feedback: wgl.get_proc("glBeginTransformFeedback")?,
                end_transform_feedback: wgl.get_proc("glEndTransformFeedback")?,

                dispatch_compute: wgl.try_get_proc("glDispatchCompute"),
                dispatch_compute_indirect: wgl.try_get_proc("glDispatchComputeIndirect"),
                memory_barrier: wgl.try_get_proc("glMemoryBarrier"),
                bind_image_texture: wgl.try_get_proc("glBindImageTexture"),
                tex_storage_2d: wgl.try_get_proc("glTexStorage2D"),
                tex_storage_3d: wgl.try_get_proc("glTexStorage3D"),
                draw_arrays_indirect: wgl.try_get_proc("glDrawArraysIndirect"),
                draw_elements_indirect: wgl.try_get_proc("glDrawElementsIndirect"),
                multi_draw_arrays_indirect: wgl.try_get_proc("glMultiDrawArraysIndirect"),
                multi_draw_elements_indirect: wgl.try_get_proc("glMultiDrawElementsIndirect"),
                copy_image_sub_data: wgl.try_get_proc("glCopyImageSubData"),
                clear_buffer_data: wgl.try_get_proc("glClearBufferData"),
                clear_buffer_sub_data: wgl.try_get_proc("glClearBufferSubData"),
                buffer_storage: wgl.try_get_proc("glBufferStorage"),
                clear_tex_image: wgl.try_get_proc("glClearTexImage"),

                get_stringi: wgl.try_get_proc("glGetStringi"),
                compressed_tex_image_2d: wgl.try_get_proc("glCompressedTexImage2D"),
                compressed_tex_sub_image_2d: wgl.try_get_proc("glCompressedTexSubImage2D"),
                patch_parameteri: wgl.try_get_proc("glPatchParameteri"),
                clip_control: wgl.try_get_proc("glClipControl"),
                provoking_vertex: wgl.try_get_proc("glProvokingVertex"),
                framebuffer_texture: wgl.try_get_proc("glFramebufferTexture"),
                framebuffer_texture_layer: wgl.try_get_proc("glFramebufferTextureLayer"),
                viewport_indexedf: wgl.try_get_proc("glViewportIndexedf"),
                enablei: wgl.try_get_proc("glEnablei"),
                disablei: wgl.try_get_proc("glDisablei"),
                blend_funci: wgl.try_get_proc("glBlendFunci"),

                create_shader_programv: wgl.try_get_proc("glCreateShaderProgramv"),
                gen_program_pipelines: wgl.try_get_proc("glGenProgramPipelines"),
                create_program_pipelines: wgl.try_get_proc("glCreateProgramPipelines"),
                delete_program_pipelines: wgl.try_get_proc("glDeleteProgramPipelines"),
                bind_program_pipeline: wgl.try_get_proc("glBindProgramPipeline"),
                use_program_stages: wgl.try_get_proc("glUseProgramStages"),
                program_uniform4f: wgl.try_get_proc("glProgramUniform4f"),
                program_uniform1f: wgl.try_get_proc("glProgramUniform1f"),

                texture_view: wgl.try_get_proc("glTextureView"),
                multi_draw_elements_indirect_count: wgl
                    .try_get_proc("glMultiDrawElementsIndirectCount")
                    .or_else(|| wgl.try_get_proc("glMultiDrawElementsIndirectCountARB")),

                create_buffers: wgl.try_get_proc("glCreateBuffers"),
                named_buffer_storage: wgl.try_get_proc("glNamedBufferStorage"),
                named_buffer_sub_data: wgl.try_get_proc("glNamedBufferSubData"),
                copy_named_buffer_sub_data: wgl.try_get_proc("glCopyNamedBufferSubData"),
                get_named_buffer_sub_data: wgl.try_get_proc("glGetNamedBufferSubData"),
                clear_named_buffer_data: wgl.try_get_proc("glClearNamedBufferData"),
                clear_named_buffer_sub_data: wgl.try_get_proc("glClearNamedBufferSubData"),
                map_named_buffer_range: wgl.try_get_proc("glMapNamedBufferRange"),
                unmap_named_buffer: wgl.try_get_proc("glUnmapNamedBuffer"),

                create_textures: wgl.try_get_proc("glCreateTextures"),
                texture_storage_2d: wgl.try_get_proc("glTextureStorage2D"),
                texture_sub_image_2d: wgl.try_get_proc("glTextureSubImage2D"),
                texture_parameteri: wgl.try_get_proc("glTextureParameteri"),
                generate_texture_mipmap: wgl.try_get_proc("glGenerateTextureMipmap"),
                bind_texture_unit: wgl.try_get_proc("glBindTextureUnit"),

                create_framebuffers: wgl.try_get_proc("glCreateFramebuffers"),
                named_framebuffer_texture: wgl.try_get_proc("glNamedFramebufferTexture"),
                named_framebuffer_draw_buffer: wgl.try_get_proc("glNamedFramebufferDrawBuffer"),
                named_framebuffer_read_buffer: wgl.try_get_proc("glNamedFramebufferReadBuffer"),
                check_named_framebuffer_status: wgl.try_get_proc("glCheckNamedFramebufferStatus"),
                clear_named_framebufferfv: wgl.try_get_proc("glClearNamedFramebufferfv"),
                blit_named_framebuffer: wgl.try_get_proc("glBlitNamedFramebuffer"),

                create_vertex_arrays: wgl.try_get_proc("glCreateVertexArrays"),
                vertex_array_vertex_buffer: wgl.try_get_proc("glVertexArrayVertexBuffer"),
                vertex_array_element_buffer: wgl.try_get_proc("glVertexArrayElementBuffer"),
                enable_vertex_array_attrib: wgl.try_get_proc("glEnableVertexArrayAttrib"),
                vertex_array_attrib_format: wgl.try_get_proc("glVertexArrayAttribFormat"),
                vertex_array_attrib_binding: wgl.try_get_proc("glVertexArrayAttribBinding"),
                vertex_array_binding_divisor: wgl.try_get_proc("glVertexArrayBindingDivisor"),
            })
        }
    }

    pub fn compile_shader(&self, kind: GLenum, source: &str) -> Result<GLuint, String> {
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

    pub fn link_program(&self, shaders: &[GLuint]) -> Result<GLuint, String> {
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

    pub fn build_program(&self, vs_src: &str, fs_src: &str) -> Result<GLuint, String> {
        let vs = self.compile_shader(GL_VERTEX_SHADER, vs_src)?;
        let fs = match self.compile_shader(GL_FRAGMENT_SHADER, fs_src) {
            Ok(s) => s,
            Err(e) => {
                unsafe {
                    (self.delete_shader)(vs);
                }
                return Err(format!("fragment {e}"));
            }
        };
        let res = self.link_program(&[vs, fs]);
        unsafe {
            (self.delete_shader)(vs);
            (self.delete_shader)(fs);
        }
        res
    }

    pub fn build_vs_gs_fs(
        &self,
        vs_src: &str,
        gs_src: &str,
        fs_src: &str,
    ) -> Result<GLuint, String> {
        let vs = self.compile_shader(GL_VERTEX_SHADER, vs_src)?;
        let gs = match self.compile_shader(GL_GEOMETRY_SHADER, gs_src) {
            Ok(s) => s,
            Err(e) => {
                unsafe {
                    (self.delete_shader)(vs);
                }
                return Err(format!("geometry {e}"));
            }
        };
        let fs = match self.compile_shader(GL_FRAGMENT_SHADER, fs_src) {
            Ok(s) => s,
            Err(e) => {
                unsafe {
                    (self.delete_shader)(vs);
                    (self.delete_shader)(gs);
                }
                return Err(format!("fragment {e}"));
            }
        };
        let res = self.link_program(&[vs, gs, fs]);
        unsafe {
            (self.delete_shader)(vs);
            (self.delete_shader)(gs);
            (self.delete_shader)(fs);
        }
        res
    }

    pub fn build_compute(&self, cs_src: &str) -> Result<GLuint, String> {
        let cs = self.compile_shader(GL_COMPUTE_SHADER, cs_src)?;
        let res = self.link_program(&[cs]);
        unsafe {
            (self.delete_shader)(cs);
        }
        res
    }

    pub fn build_tess_program(
        &self,
        vs_src: &str,
        tcs_src: &str,
        tes_src: &str,
        fs_src: &str,
    ) -> Result<GLuint, String> {
        let vs = self.compile_shader(GL_VERTEX_SHADER, vs_src)?;
        let tcs = match self.compile_shader(GL_TESS_CONTROL_SHADER, tcs_src) {
            Ok(s) => s,
            Err(e) => {
                unsafe { (self.delete_shader)(vs) };
                return Err(format!("tcs {e}"));
            }
        };
        let tes = match self.compile_shader(GL_TESS_EVALUATION_SHADER, tes_src) {
            Ok(s) => s,
            Err(e) => {
                unsafe {
                    (self.delete_shader)(vs);
                    (self.delete_shader)(tcs);
                }
                return Err(format!("tes {e}"));
            }
        };
        let fs = match self.compile_shader(GL_FRAGMENT_SHADER, fs_src) {
            Ok(s) => s,
            Err(e) => {
                unsafe {
                    (self.delete_shader)(vs);
                    (self.delete_shader)(tcs);
                    (self.delete_shader)(tes);
                }
                return Err(format!("fragment {e}"));
            }
        };
        let res = self.link_program(&[vs, tcs, tes, fs]);
        unsafe {
            (self.delete_shader)(vs);
            (self.delete_shader)(tcs);
            (self.delete_shader)(tes);
            (self.delete_shader)(fs);
        }
        res
    }

    pub fn build_tess_gs_program(
        &self,
        vs_src: &str,
        tcs_src: &str,
        tes_src: &str,
        gs_src: &str,
        fs_src: &str,
    ) -> Result<GLuint, String> {
        let vs = self.compile_shader(GL_VERTEX_SHADER, vs_src)?;
        let tcs = match self.compile_shader(GL_TESS_CONTROL_SHADER, tcs_src) {
            Ok(s) => s,
            Err(e) => {
                unsafe { (self.delete_shader)(vs) };
                return Err(format!("tcs {e}"));
            }
        };
        let tes = match self.compile_shader(GL_TESS_EVALUATION_SHADER, tes_src) {
            Ok(s) => s,
            Err(e) => {
                unsafe {
                    (self.delete_shader)(vs);
                    (self.delete_shader)(tcs);
                }
                return Err(format!("tes {e}"));
            }
        };
        let gs = match self.compile_shader(GL_GEOMETRY_SHADER, gs_src) {
            Ok(s) => s,
            Err(e) => {
                unsafe {
                    (self.delete_shader)(vs);
                    (self.delete_shader)(tcs);
                    (self.delete_shader)(tes);
                }
                return Err(format!("geometry {e}"));
            }
        };
        let fs = match self.compile_shader(GL_FRAGMENT_SHADER, fs_src) {
            Ok(s) => s,
            Err(e) => {
                unsafe {
                    (self.delete_shader)(vs);
                    (self.delete_shader)(tcs);
                    (self.delete_shader)(tes);
                    (self.delete_shader)(gs);
                }
                return Err(format!("fragment {e}"));
            }
        };
        let res = self.link_program(&[vs, tcs, tes, gs, fs]);
        unsafe {
            (self.delete_shader)(vs);
            (self.delete_shader)(tcs);
            (self.delete_shader)(tes);
            (self.delete_shader)(gs);
            (self.delete_shader)(fs);
        }
        res
    }

    pub fn build_tfb_program(&self, vs_src: &str, varyings: &[&str]) -> Result<GLuint, String> {
        let vs = self.compile_shader(GL_VERTEX_SHADER, vs_src)?;
        let prog = unsafe { (self.create_program)() };
        if prog == 0 {
            unsafe {
                (self.delete_shader)(vs);
            }
            return Err("glCreateProgram returned 0".to_string());
        }
        let c_varyings: Result<Vec<CString>, _> = varyings.iter().map(|s| CString::new(*s)).collect();
        let c_varyings = match c_varyings {
            Ok(v) => v,
            Err(_) => {
                unsafe {
                    (self.delete_program)(prog);
                    (self.delete_shader)(vs);
                }
                return Err("varying name contains NUL".to_string());
            }
        };
        let ptrs: Vec<*const c_char> = c_varyings.iter().map(|s| s.as_ptr()).collect();
        unsafe {
            (self.attach_shader)(prog, vs);
            (self.transform_feedback_varyings)(
                prog,
                ptrs.len() as GLsizei,
                ptrs.as_ptr(),
                GL_INTERLEAVED_ATTRIBS,
            );
            (self.link_program)(prog);
            (self.delete_shader)(vs);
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
            return Err(format!("TFB program link failed: {}", log.trim()));
        }
        Ok(prog)
    }
}

// ---------------------------------------------------------------------------
// Shared GLSL shaders cached on GlFixture
// ---------------------------------------------------------------------------
pub const QUAD_VS_330: &str = r#"#version 330 core
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec2 aUv;
uniform float uZ;
out vec2 vUv;
void main() {
    gl_Position = vec4(aPos, uZ, 1.0);
    vUv = aUv;
}
"#;

pub const SOLID_FS_330: &str = r#"#version 330 core
uniform vec4 uColor;
out vec4 FragColor;
void main() {
    FragColor = uColor;
}
"#;

pub const TEX2D_FS_330: &str = r#"#version 330 core
in vec2 vUv;
uniform sampler2D uTex;
out vec4 FragColor;
void main() {
    FragColor = texture(uTex, vUv);
}
"#;

pub const TRI_VS_330: &str = r#"#version 330 core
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

pub const TRI_FS_330: &str = r#"#version 330 core
in vec3 vColor;
out vec4 FragColor;
void main() {
    FragColor = vec4(vColor, 1.0);
}
"#;

/// Interleaved `(x, y, r, g, b)` vertices for a large RGB triangle.
pub const TRI_VERTICES: [f32; 15] = [
    -0.80, -0.70, 1.0, 0.15, 0.10, // bottom-left
    0.80, -0.70, 0.10, 1.0, 0.25, // bottom-right
    0.00, 0.85, 0.15, 0.30, 1.0, // top
];

/// Full-screen quad vertices: `(x, y, u, v)` x 6 (CCW winding).
const FULLSCREEN_QUAD_VERTS: [f32; 24] = [
    -1.0, -1.0, 0.0, 0.0,
    1.0, -1.0, 1.0, 0.0,
    1.0, 1.0, 1.0, 1.0,
    -1.0, -1.0, 0.0, 0.0,
    1.0, 1.0, 1.0, 1.0,
    -1.0, 1.0, 0.0, 1.0,
];

/// Shared OpenGL 4.6 Core fixture created once per `run_tests`.
pub struct GlFixture {
    pub ctx: GlContext,
    pub gl: Option<GlProcs>,
    pub empty_vao: GLuint,
    pub quad_vao: GLuint,
    pub quad_vbo: GLuint,
    pub prog_solid: GLuint,
    pub prog_tex2d: GLuint,
    pub prog_tri: GLuint,
}

impl GlFixture {
    pub fn create(wd: &WatchdogHandle) -> Result<Self, String> {
        let ctx = GlContext::create_offscreen("Helios GL 4.6 Deep Suite Fixture", 256, 256, wd)?;
        if !ctx.version.at_least(3, 3) {
            return Ok(Self {
                ctx,
                gl: None,
                empty_vao: 0,
                quad_vao: 0,
                quad_vbo: 0,
                prog_solid: 0,
                prog_tex2d: 0,
                prog_tri: 0,
            });
        }

        wd.beat("load_gl46_procs", 0);
        let gl = GlProcs::load(ctx.wgl)?;

        wd.beat("build_shared_gl_resources", 0);
        let prog_solid = gl.build_program(QUAD_VS_330, SOLID_FS_330)?;
        let prog_tex2d = gl.build_program(QUAD_VS_330, TEX2D_FS_330)?;
        let prog_tri = gl.build_program(TRI_VS_330, TRI_FS_330)?;

        let mut empty_vao: GLuint = 0;
        let mut quad_vao: GLuint = 0;
        let mut quad_vbo: GLuint = 0;
        unsafe {
            (gl.gen_vertex_arrays)(1, &mut empty_vao);
            (gl.gen_vertex_arrays)(1, &mut quad_vao);
            (gl.bind_vertex_array)(quad_vao);
            (gl.gen_buffers)(1, &mut quad_vbo);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, quad_vbo);
            (gl.buffer_data)(
                GL_ARRAY_BUFFER,
                size_of::<[f32; 24]>() as GLsizeiptr,
                FULLSCREEN_QUAD_VERTS.as_ptr() as *const c_void,
                GL_STATIC_DRAW,
            );
            let stride = (4 * size_of::<f32>()) as GLsizei;
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, stride, ptr::null());
            (gl.enable_vertex_attrib_array)(1);
            (gl.vertex_attrib_pointer)(
                1,
                2,
                GL_FLOAT,
                GL_FALSE,
                stride,
                (2 * size_of::<f32>()) as *const c_void,
            );
            (gl.bind_vertex_array)(0);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, 0);
        }

        let _ = ctx.wgl.drain_gl_errors();

        let fx = Self {
            ctx,
            gl: Some(gl),
            empty_vao,
            quad_vao,
            quad_vbo,
            prog_solid,
            prog_tex2d,
            prog_tri,
        };
        fx.reset_state();
        Ok(fx)
    }

    #[inline]
    pub fn wgl(&self) -> &'static WglLib {
        self.ctx.wgl
    }

    pub fn require_gl(&self, major: u32, minor: u32) -> Result<&GlProcs, CaseOutcome> {
        if !self.ctx.version.at_least(major, minor) {
            return Err(CaseOutcome::Skip(format!(
                "requires GL >= {major}.{minor} (active: GL {}.{} / {})",
                self.ctx.version.major, self.ctx.version.minor, self.ctx.renderer
            )));
        }
        match self.gl.as_ref() {
            Some(g) => Ok(g),
            None => Err(CaseOutcome::Skip(format!(
                "GL {major}.{minor} entry points unavailable on {}",
                self.ctx.renderer
            ))),
        }
    }

    pub fn require_compute(&self) -> Result<(&GlProcs, FnGlDispatchCompute, FnGlMemoryBarrier), CaseOutcome> {
        let gl = self.require_gl(4, 3)?;
        match (gl.dispatch_compute, gl.memory_barrier) {
            (Some(dc), Some(mb)) => Ok((gl, dc, mb)),
            _ => Err(CaseOutcome::Skip(format!(
                "requires glDispatchCompute + glMemoryBarrier (GL {}.{} / {})",
                self.ctx.version.major, self.ctx.version.minor, self.ctx.renderer
            ))),
        }
    }

    pub fn renderer_kind(&self) -> RendererKind {
        super::classify_renderer(&self.ctx.renderer)
    }

    pub fn get_int(&self, pname: GLenum) -> GLint {
        let mut val: GLint = 0;
        unsafe {
            (self.wgl().gl_get_integerv)(pname, &mut val);
        }
        val
    }

    /// Core-profile-safe OpenGL extension check using `glGetStringi(GL_EXTENSIONS, i)`.
    pub fn has_extension(&self, name: &str) -> bool {
        let Some(gl) = self.gl.as_ref() else {
            return false;
        };
        let Some(get_stringi) = gl.get_stringi else {
            return false;
        };
        let count = self.get_int(GL_NUM_EXTENSIONS).max(0) as GLuint;
        for i in 0..count {
            let ptr = unsafe { get_stringi(GL_EXTENSIONS, i) };
            if !ptr.is_null() {
                if let Ok(ext) = unsafe { CStr::from_ptr(ptr as *const c_char) }.to_str() {
                    if ext == name {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Reset all OpenGL pipeline state, bindings, pixel store modes, and drain errors
    /// so no test can leak state into the next test.
    pub fn reset_state(&self) {
        let w = self.wgl();
        unsafe {
            (w.gl_disable)(GL_BLEND);
            (w.gl_blend_func)(GL_ONE, GL_ZERO);
            (w.gl_disable)(GL_DEPTH_TEST);
            (w.gl_depth_func)(GL_LESS);
            (w.gl_depth_mask)(GL_TRUE);
            (w.gl_clear_depth)(1.0);
            (w.gl_disable)(GL_STENCIL_TEST);
            (w.gl_stencil_func)(GL_ALWAYS, 0, 0xFF);
            (w.gl_stencil_op)(GL_KEEP, GL_KEEP, GL_KEEP);
            (w.gl_stencil_mask)(0xFF);
            (w.gl_clear_stencil)(0);
            (w.gl_disable)(GL_SCISSOR_TEST);
            (w.gl_disable)(GL_CULL_FACE);
            (w.gl_cull_face)(GL_BACK);
            (w.gl_front_face)(GL_CCW);
            (w.gl_polygon_mode)(GL_FRONT_AND_BACK, GL_FILL);
            (w.gl_color_mask)(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
            (w.gl_disable)(GL_FRAMEBUFFER_SRGB);
            (w.gl_disable)(GL_RASTERIZER_DISCARD);
            (w.gl_disable)(GL_DEPTH_CLAMP);
            (w.gl_disable)(GL_SAMPLE_ALPHA_TO_COVERAGE);
            (w.gl_disable)(GL_POLYGON_OFFSET_FILL);
            (w.gl_disable)(GL_CLIP_DISTANCE0);
            (w.gl_disable)(GL_COLOR_LOGIC_OP);
            if let Some(dr) = w.gl_depth_range {
                dr(0.0, 1.0);
            }
            if let Some(po) = w.gl_polygon_offset {
                po(0.0, 0.0);
            }
            if let Some(lo) = w.gl_logic_op {
                lo(GL_COPY);
            }
            (w.gl_clear_color)(0.0, 0.0, 0.0, 1.0);
            (w.gl_viewport)(0, 0, 256, 256);

            (w.gl_pixel_storei)(GL_PACK_ALIGNMENT, 1);
            (w.gl_pixel_storei)(GL_PACK_ROW_LENGTH, 0);
            (w.gl_pixel_storei)(GL_PACK_SKIP_PIXELS, 0);
            (w.gl_pixel_storei)(GL_PACK_SKIP_ROWS, 0);
            (w.gl_pixel_storei)(GL_UNPACK_ALIGNMENT, 1);
            (w.gl_pixel_storei)(GL_UNPACK_ROW_LENGTH, 0);
            (w.gl_pixel_storei)(GL_UNPACK_SKIP_PIXELS, 0);
            (w.gl_pixel_storei)(GL_UNPACK_SKIP_ROWS, 0);
        }

        if let Some(gl) = self.gl.as_ref() {
            unsafe {
                (gl.blend_equation)(GL_FUNC_ADD);
                (gl.bind_framebuffer)(GL_FRAMEBUFFER, 0);
                (gl.bind_renderbuffer)(GL_RENDERBUFFER, 0);
                (gl.bind_vertex_array)(0);
                (gl.use_program)(0);
                for &target in &[
                    GL_ARRAY_BUFFER,
                    GL_ELEMENT_ARRAY_BUFFER,
                    GL_PIXEL_PACK_BUFFER,
                    GL_PIXEL_UNPACK_BUFFER,
                    GL_UNIFORM_BUFFER,
                    GL_COPY_READ_BUFFER,
                    GL_COPY_WRITE_BUFFER,
                    GL_TRANSFORM_FEEDBACK_BUFFER,
                ] {
                    (gl.bind_buffer)(target, 0);
                }
                if self.ctx.version.at_least(4, 3) {
                    (gl.bind_buffer)(GL_SHADER_STORAGE_BUFFER, 0);
                    (gl.bind_buffer)(GL_DRAW_INDIRECT_BUFFER, 0);
                    (gl.bind_buffer)(GL_DISPATCH_INDIRECT_BUFFER, 0);
                    (gl.bind_buffer)(GL_ATOMIC_COUNTER_BUFFER, 0);
                }
                if self.ctx.version.at_least(4, 6) {
                    (gl.bind_buffer)(GL_PARAMETER_BUFFER, 0);
                }
                if let Some(cc) = gl.clip_control {
                    cc(GL_LOWER_LEFT, GL_NEGATIVE_ONE_TO_ONE);
                }
                if let Some(pv) = gl.provoking_vertex {
                    pv(GL_LAST_VERTEX_CONVENTION);
                }
                if let Some(bpp) = gl.bind_program_pipeline {
                    bpp(0);
                }
                if let Some(pp) = gl.patch_parameteri {
                    pp(GL_PATCH_VERTICES, 3);
                }
                for unit in 0..4u32 {
                    (gl.active_texture)(GL_TEXTURE0 + unit);
                    (w.gl_bind_texture)(GL_TEXTURE_2D, 0);
                    (gl.bind_sampler)(unit, 0);
                }
                (gl.active_texture)(GL_TEXTURE0);
            }
        }
        let _ = w.drain_gl_errors();
    }

    pub fn check_gl_error(&self, stage: &str) -> Result<(), String> {
        if let Some(err) = self.wgl().drain_gl_errors() {
            Err(format!("OpenGL error at {stage}: 0x{err:04X}"))
        } else {
            Ok(())
        }
    }

    pub fn uniform_loc(&self, prog: GLuint, name: &str) -> GLint {
        let Some(gl) = self.gl.as_ref() else {
            return -1;
        };
        let Ok(cname) = CString::new(name) else {
            return -1;
        };
        unsafe { (gl.get_uniform_location)(prog, cname.as_ptr()) }
    }

    /// Create an FBO with a single `GL_TEXTURE_2D` color attachment of the given format.
    pub fn create_fbo_format(
        &self,
        w: u32,
        h: u32,
        internal_fmt: GLint,
        format: GLenum,
        ty: GLenum,
    ) -> Result<(GLuint, GLuint), String> {
        let gl = self
            .gl
            .as_ref()
            .ok_or_else(|| "GL 3.3 procs not loaded".to_string())?;
        let wgl = self.wgl();
        let mut tex: GLuint = 0;
        let mut fbo: GLuint = 0;
        unsafe {
            (wgl.gl_gen_textures)(1, &mut tex);
            (wgl.gl_bind_texture)(GL_TEXTURE_2D, tex);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            (wgl.gl_tex_image_2d)(
                GL_TEXTURE_2D,
                0,
                internal_fmt,
                w as GLsizei,
                h as GLsizei,
                0,
                format,
                ty,
                ptr::null(),
            );

            (gl.gen_framebuffers)(1, &mut fbo);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (gl.framebuffer_texture_2d)(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
            if let Some(rb) = wgl.gl_read_buffer {
                rb(GL_COLOR_ATTACHMENT0);
            }
            let att = GL_COLOR_ATTACHMENT0;
            (gl.draw_buffers)(1, &att);
        }
        let status = unsafe { (gl.check_framebuffer_status)(GL_FRAMEBUFFER) };
        if status != GL_FRAMEBUFFER_COMPLETE {
            unsafe {
                (gl.bind_framebuffer)(GL_FRAMEBUFFER, 0);
                (gl.delete_framebuffers)(1, &fbo);
                (wgl.gl_delete_textures)(1, &tex);
            }
            return Err(format!(
                "FBO incomplete for internal_fmt=0x{internal_fmt:04X} (status=0x{status:04X})"
            ));
        }
        Ok((fbo, tex))
    }

    pub fn create_fbo_rgba8(&self, w: u32, h: u32) -> Result<(GLuint, GLuint), String> {
        self.create_fbo_format(w, h, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE)
    }

    pub fn delete_fbo_tex(&self, fbo: GLuint, tex: GLuint) {
        if let Some(gl) = self.gl.as_ref() {
            unsafe {
                (gl.bind_framebuffer)(GL_FRAMEBUFFER, 0);
                if fbo != 0 {
                    (gl.delete_framebuffers)(1, &fbo);
                }
            }
        }
        if tex != 0 {
            unsafe {
                (self.wgl().gl_delete_textures)(1, &tex);
            }
        }
    }

    pub fn draw_solid_quad(&self, r: f32, g: f32, b: f32, a: f32, z: f32) {
        if let Some(gl) = self.gl.as_ref() {
            let loc_color = self.uniform_loc(self.prog_solid, "uColor");
            let loc_z = self.uniform_loc(self.prog_solid, "uZ");
            unsafe {
                (gl.use_program)(self.prog_solid);
                if loc_color >= 0 {
                    (gl.uniform4f)(loc_color, r, g, b, a);
                }
                if loc_z >= 0 {
                    (gl.uniform1f)(loc_z, z);
                }
                (gl.bind_vertex_array)(self.quad_vao);
                (self.wgl().gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            }
        }
    }

    pub fn draw_textured_quad(&self, tex: GLuint) {
        if let Some(gl) = self.gl.as_ref() {
            let loc_tex = self.uniform_loc(self.prog_tex2d, "uTex");
            let loc_z = self.uniform_loc(self.prog_tex2d, "uZ");
            unsafe {
                (gl.use_program)(self.prog_tex2d);
                (gl.active_texture)(GL_TEXTURE0);
                (self.wgl().gl_bind_texture)(GL_TEXTURE_2D, tex);
                if loc_tex >= 0 {
                    (gl.uniform1i)(loc_tex, 0);
                }
                if loc_z >= 0 {
                    (gl.uniform1f)(loc_z, 0.0);
                }
                (gl.bind_vertex_array)(self.quad_vao);
                (self.wgl().gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            }
        }
    }

    pub fn read_fbo_rgba8(&self, fbo: GLuint, w: u32, h: u32) -> Vec<u8> {
        let mut pixels = vec![0u8; (w as usize) * (h as usize) * 4];
        if let Some(gl) = self.gl.as_ref() {
            unsafe {
                (gl.bind_framebuffer)(GL_READ_FRAMEBUFFER, fbo);
                if let Some(rb) = self.wgl().gl_read_buffer {
                    rb(if fbo == 0 { GL_BACK } else { GL_COLOR_ATTACHMENT0 });
                }
                (self.wgl().gl_pixel_storei)(GL_PACK_ALIGNMENT, 1);
                (self.wgl().gl_finish)();
                (self.wgl().gl_read_pixels)(
                    0,
                    0,
                    w as GLsizei,
                    h as GLsizei,
                    GL_RGBA,
                    GL_UNSIGNED_BYTE,
                    pixels.as_mut_ptr() as *mut c_void,
                );
            }
        }
        pixels
    }

    pub fn read_fbo_attachment_rgba8(&self, fbo: GLuint, attachment: GLenum, w: u32, h: u32) -> Vec<u8> {
        let mut pixels = vec![0u8; (w as usize) * (h as usize) * 4];
        if let Some(gl) = self.gl.as_ref() {
            unsafe {
                (gl.bind_framebuffer)(GL_READ_FRAMEBUFFER, fbo);
                if let Some(rb) = self.wgl().gl_read_buffer {
                    rb(attachment);
                }
                (self.wgl().gl_pixel_storei)(GL_PACK_ALIGNMENT, 1);
                (self.wgl().gl_finish)();
                (self.wgl().gl_read_pixels)(
                    0,
                    0,
                    w as GLsizei,
                    h as GLsizei,
                    GL_RGBA,
                    GL_UNSIGNED_BYTE,
                    pixels.as_mut_ptr() as *mut c_void,
                );
            }
        }
        pixels
    }

    pub fn read_fbo_f32(&self, fbo: GLuint, w: u32, h: u32, format: GLenum, comps: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; (w as usize) * (h as usize) * comps];
        if let Some(gl) = self.gl.as_ref() {
            unsafe {
                (gl.bind_framebuffer)(GL_READ_FRAMEBUFFER, fbo);
                if let Some(rb) = self.wgl().gl_read_buffer {
                    rb(GL_COLOR_ATTACHMENT0);
                }
                (self.wgl().gl_pixel_storei)(GL_PACK_ALIGNMENT, 1);
                (self.wgl().gl_finish)();
                (self.wgl().gl_read_pixels)(
                    0,
                    0,
                    w as GLsizei,
                    h as GLsizei,
                    format,
                    GL_FLOAT,
                    out.as_mut_ptr() as *mut c_void,
                );
            }
        }
        out
    }

    pub fn read_fbo_u32(&self, fbo: GLuint, w: u32, h: u32, format: GLenum, comps: usize) -> Vec<u32> {
        let mut out = vec![0u32; (w as usize) * (h as usize) * comps];
        if let Some(gl) = self.gl.as_ref() {
            unsafe {
                (gl.bind_framebuffer)(GL_READ_FRAMEBUFFER, fbo);
                if let Some(rb) = self.wgl().gl_read_buffer {
                    rb(GL_COLOR_ATTACHMENT0);
                }
                (self.wgl().gl_pixel_storei)(GL_PACK_ALIGNMENT, 1);
                (self.wgl().gl_finish)();
                (self.wgl().gl_read_pixels)(
                    0,
                    0,
                    w as GLsizei,
                    h as GLsizei,
                    format,
                    GL_UNSIGNED_INT,
                    out.as_mut_ptr() as *mut c_void,
                );
            }
        }
        out
    }

    pub fn upload_buffer<T: Pod>(&self, target: GLenum, data: &[T], usage: GLenum) -> GLuint {
        let gl = self.gl.as_ref().expect("GL 3.3 required");
        let bytes = bytemuck::cast_slice::<T, u8>(data);
        let mut buf: GLuint = 0;
        unsafe {
            (gl.gen_buffers)(1, &mut buf);
            (gl.bind_buffer)(target, buf);
            (gl.buffer_data)(
                target,
                bytes.len() as GLsizeiptr,
                bytes.as_ptr() as *const c_void,
                usage,
            );
        }
        buf
    }

    pub fn create_empty_buffer(&self, target: GLenum, byte_len: usize, usage: GLenum) -> GLuint {
        let gl = self.gl.as_ref().expect("GL 3.3 required");
        let mut buf: GLuint = 0;
        unsafe {
            (gl.gen_buffers)(1, &mut buf);
            (gl.bind_buffer)(target, buf);
            (gl.buffer_data)(target, byte_len as GLsizeiptr, ptr::null(), usage);
        }
        buf
    }

    pub fn readback_buffer<T: Pod + Default>(&self, target: GLenum, buf: GLuint, count: usize) -> Vec<T> {
        let gl = self.gl.as_ref().expect("GL 3.3 required");
        let mut out = vec![T::default(); count];
        let bytes = bytemuck::cast_slice_mut::<T, u8>(&mut out);
        unsafe {
            (gl.bind_buffer)(target, buf);
            (gl.get_buffer_sub_data)(
                target,
                0,
                bytes.len() as GLsizeiptr,
                bytes.as_mut_ptr() as *mut c_void,
            );
        }
        out
    }

    pub fn delete_buffers(&self, bufs: &[GLuint]) {
        if let Some(gl) = self.gl.as_ref() {
            if !bufs.is_empty() {
                unsafe {
                    (gl.delete_buffers)(bufs.len() as GLsizei, bufs.as_ptr());
                }
            }
        }
    }

    pub fn delete_textures(&self, texs: &[GLuint]) {
        if !texs.is_empty() {
            unsafe {
                (self.wgl().gl_delete_textures)(texs.len() as GLsizei, texs.as_ptr());
            }
        }
    }
}

impl Drop for GlFixture {
    fn drop(&mut self) {
        if let Some(gl) = self.gl.as_ref() {
            unsafe {
                (gl.bind_framebuffer)(GL_FRAMEBUFFER, 0);
                (gl.bind_vertex_array)(0);
                (gl.use_program)(0);
                if self.prog_solid != 0 {
                    (gl.delete_program)(self.prog_solid);
                }
                if self.prog_tex2d != 0 {
                    (gl.delete_program)(self.prog_tex2d);
                }
                if self.prog_tri != 0 {
                    (gl.delete_program)(self.prog_tri);
                }
                if self.quad_vbo != 0 {
                    (gl.delete_buffers)(1, &self.quad_vbo);
                }
                if self.quad_vao != 0 {
                    (gl.delete_vertex_arrays)(1, &self.quad_vao);
                }
                if self.empty_vao != 0 {
                    (gl.delete_vertex_arrays)(1, &self.empty_vao);
                }
            }
        }
    }
}

/// Helper: draw an animated frame using GL 1.1 fixed-function fallback.
pub fn draw_gl11_frame(wgl: &WglLib, w: u32, h: u32, phase: f32) {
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

/// Convert a `Result<TestMetrics, String>` into `CaseOutcome`, automatically checking GL errors.
pub fn finish_case(fx: &GlFixture, stage: &str, res: Result<crate::report::TestMetrics, String>) -> CaseOutcome {
    let err_opt = fx.wgl().drain_gl_errors();
    fx.reset_state();
    match res {
        Ok(metrics) => {
            if let Some(code) = err_opt {
                CaseOutcome::Fail {
                    error: format!("OpenGL error during {stage}: 0x{code:04X}"),
                    metrics,
                }
            } else {
                CaseOutcome::Pass(metrics)
            }
        }
        Err(error) => CaseOutcome::Fail {
            error,
            metrics: crate::report::TestMetrics::default(),
        },
    }
}

/// Sample pixel `(x, y)` from a tightly-packed RGBA8 buffer of width `w`.
#[inline]
pub fn sample_rgba8(pixels: &[u8], w: u32, x: u32, y: u32) -> [u8; 4] {
    let idx = ((y as usize) * (w as usize) + (x as usize)) * 4;
    [pixels[idx], pixels[idx + 1], pixels[idx + 2], pixels[idx + 3]]
}

/// Assert an RGBA8 pixel matches `expected` within per-channel `tol`.
pub fn check_pixel_rgba8(
    label: &str,
    got: [u8; 4],
    expected: [u8; 4],
    tol: u8,
) -> Result<(), String> {
    for c in 0..4 {
        if got[c].abs_diff(expected[c]) > tol {
            return Err(format!(
                "{label}: pixel mismatch got={got:?} expected={expected:?} (tol={tol})"
            ));
        }
    }
    Ok(())
}

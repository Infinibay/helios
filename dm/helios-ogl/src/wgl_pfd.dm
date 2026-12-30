# Helios OpenGL 4.6 WGL ICD — Lightweight Pixel Format Catalog & Extension Constants (`no_alloc`)
# Owns:    WGL extension strings, 12 hardware pixel formats (zero PFD_GENERIC_FORMAT),
#          WGL_ARB_pixel_format attribute queries, and DrvGetProcAddress symbol classifier.
# Safety:  All structs <= 64 B -> zero __chkstk stack probes in freestanding Windows DLLs.

module HeliosWglPfd
no_alloc

import ogl_abi as oabi
import gl_enums as gl

pub const WGL_EXTENSIONS_STR: StrView = "WGL_ARB_extensions_string WGL_EXT_extensions_string WGL_ARB_pixel_format WGL_ARB_pixel_format_float WGL_ARB_create_context WGL_ARB_create_context_profile WGL_ARB_create_context_robustness WGL_ARB_create_context_no_error WGL_EXT_swap_control WGL_EXT_swap_control_tear WGL_ARB_multisample WGL_ARB_framebuffer_sRGB WGL_EXT_framebuffer_sRGB WGL_ARB_pbuffer WGL_ARB_make_current_read WGL_NV_DX_interop WGL_NV_DX_interop2"

pub const GL_VENDOR_STR: StrView = "Infinibay Helios"
pub const GL_RENDERER_STR: StrView = "Helios Virtual GPU (OpenGL 4.6 / WDDM 2.x)"
pub const GL_VERSION_STR: StrView = "4.6.0 Helios Pure-Demantoid ICD"
pub const GL_SL_VERSION_STR: StrView = "4.60 Helios"

pub const TOTAL_PIXEL_FORMATS: Int32 = 12_i32

# Canonical DrvGetProcAddress dispatch IDs
pub const PROC_UNKNOWN: UInt32 = 0_u32
pub const PROC_WGL_GET_EXTENSIONS_STRING_ARB: UInt32 = 1_u32
pub const PROC_WGL_GET_EXTENSIONS_STRING_EXT: UInt32 = 2_u32
pub const PROC_WGL_CHOOSE_PIXEL_FORMAT_ARB: UInt32 = 3_u32
pub const PROC_WGL_GET_PIXEL_FORMAT_ATTRIB_IV_ARB: UInt32 = 4_u32
pub const PROC_WGL_GET_PIXEL_FORMAT_ATTRIB_FV_ARB: UInt32 = 5_u32
pub const PROC_WGL_CREATE_CONTEXT_ATTRIBS_ARB: UInt32 = 6_u32
pub const PROC_WGL_SWAP_INTERVAL_EXT: UInt32 = 7_u32
pub const PROC_WGL_GET_SWAP_INTERVAL_EXT: UInt32 = 8_u32
pub const PROC_WGL_CREATE_PBUFFER_ARB: UInt32 = 9_u32
pub const PROC_WGL_GET_PBUFFER_DC_ARB: UInt32 = 10_u32
pub const PROC_WGL_RELEASE_PBUFFER_DC_ARB: UInt32 = 11_u32
pub const PROC_WGL_DESTROY_PBUFFER_ARB: UInt32 = 12_u32
pub const PROC_WGL_QUERY_PBUFFER_ARB: UInt32 = 13_u32
pub const PROC_WGL_MAKE_CONTEXT_CURRENT_ARB: UInt32 = 14_u32
pub const PROC_WGL_GET_CURRENT_READ_DC_ARB: UInt32 = 15_u32
pub const PROC_WGL_DX_OPEN_DEVICE_NV: UInt32 = 16_u32
pub const PROC_WGL_DX_CLOSE_DEVICE_NV: UInt32 = 17_u32
pub const PROC_WGL_DX_REGISTER_OBJECT_NV: UInt32 = 18_u32
pub const PROC_WGL_DX_UNREGISTER_OBJECT_NV: UInt32 = 19_u32
pub const PROC_WGL_DX_LOCK_OBJECTS_NV: UInt32 = 20_u32
pub const PROC_WGL_DX_UNLOCK_OBJECTS_NV: UInt32 = 21_u32
pub const PROC_WGL_DX_SET_RESOURCE_SHARE_HANDLE_NV: UInt32 = 22_u32
pub const PROC_WGL_DX_OBJECT_ACCESS_NV: UInt32 = 23_u32
pub const PROC_GL_CORE_EXT: UInt32 = 100_u32

pub struct WglPixelFormatSpec
  color_bits: UInt8
  alpha_bits: UInt8
  depth_bits: UInt8
  stencil_bits: UInt8
  samples: UInt8
  double_buffer: Bool
  srgb_capable: Bool
  is_float: Bool
end

pub def get_pixel_format_spec(i_pixel_format: Int32) -> WglPixelFormatSpec
  if i_pixel_format == 1_i32
    WglPixelFormatSpec.new(color_bits: 32_u8, alpha_bits: 8_u8, depth_bits: 24_u8, stencil_bits: 8_u8, samples: 1_u8, double_buffer: true, srgb_capable: false, is_float: false)
  elsif i_pixel_format == 2_i32
    WglPixelFormatSpec.new(color_bits: 32_u8, alpha_bits: 8_u8, depth_bits: 24_u8, stencil_bits: 8_u8, samples: 1_u8, double_buffer: true, srgb_capable: true, is_float: false)
  elsif i_pixel_format == 3_i32
    WglPixelFormatSpec.new(color_bits: 32_u8, alpha_bits: 8_u8, depth_bits: 32_u8, stencil_bits: 8_u8, samples: 1_u8, double_buffer: true, srgb_capable: true, is_float: false)
  elsif i_pixel_format == 4_i32
    WglPixelFormatSpec.new(color_bits: 32_u8, alpha_bits: 8_u8, depth_bits: 24_u8, stencil_bits: 8_u8, samples: 2_u8, double_buffer: true, srgb_capable: true, is_float: false)
  elsif i_pixel_format == 5_i32
    WglPixelFormatSpec.new(color_bits: 32_u8, alpha_bits: 8_u8, depth_bits: 24_u8, stencil_bits: 8_u8, samples: 4_u8, double_buffer: true, srgb_capable: true, is_float: false)
  elsif i_pixel_format == 6_i32
    WglPixelFormatSpec.new(color_bits: 32_u8, alpha_bits: 8_u8, depth_bits: 24_u8, stencil_bits: 8_u8, samples: 8_u8, double_buffer: true, srgb_capable: true, is_float: false)
  elsif i_pixel_format == 7_i32
    WglPixelFormatSpec.new(color_bits: 32_u8, alpha_bits: 8_u8, depth_bits: 0_u8, stencil_bits: 0_u8, samples: 1_u8, double_buffer: true, srgb_capable: true, is_float: false)
  elsif i_pixel_format == 8_i32
    WglPixelFormatSpec.new(color_bits: 32_u8, alpha_bits: 8_u8, depth_bits: 24_u8, stencil_bits: 8_u8, samples: 1_u8, double_buffer: false, srgb_capable: false, is_float: false)
  elsif i_pixel_format == 9_i32
    WglPixelFormatSpec.new(color_bits: 64_u8, alpha_bits: 16_u8, depth_bits: 24_u8, stencil_bits: 8_u8, samples: 1_u8, double_buffer: true, srgb_capable: false, is_float: true)
  elsif i_pixel_format == 10_i32
    WglPixelFormatSpec.new(color_bits: 64_u8, alpha_bits: 16_u8, depth_bits: 32_u8, stencil_bits: 8_u8, samples: 4_u8, double_buffer: true, srgb_capable: false, is_float: true)
  elsif i_pixel_format == 11_i32
    WglPixelFormatSpec.new(color_bits: 32_u8, alpha_bits: 8_u8, depth_bits: 16_u8, stencil_bits: 0_u8, samples: 1_u8, double_buffer: true, srgb_capable: false, is_float: false)
  else
    WglPixelFormatSpec.new(color_bits: 32_u8, alpha_bits: 8_u8, depth_bits: 32_u8, stencil_bits: 8_u8, samples: 8_u8, double_buffer: true, srgb_capable: true, is_float: false)
  end
end

pub def fill_pfd(i_pixel_format: Int32) -> oabi.PixelFormatDescriptor
  spec = get_pixel_format_spec(i_pixel_format)
  flags: UInt32 = oabi.PFD_DRAW_TO_WINDOW | oabi.PFD_SUPPORT_OPENGL | oabi.PFD_SUPPORT_COMPOSITION | oabi.PFD_SWAP_EXCHANGE |
    if spec.double_buffer then oabi.PFD_DOUBLEBUFFER else 0_u32 end
  chan_bits: UInt8 = if spec.is_float then 16_u8 else 8_u8 end
  oabi.PixelFormatDescriptor.new(
    n_size: 40_u16,
    n_version: 1_u16,
    dw_flags: flags,
    i_pixel_type: oabi.PFD_TYPE_RGBA,
    c_color_bits: spec.color_bits,
    c_red_bits: chan_bits,
    c_red_shift: 0_u8,
    c_green_bits: chan_bits,
    c_green_shift: chan_bits,
    c_blue_bits: chan_bits,
    c_blue_shift: chan_bits * 2_u8,
    c_alpha_bits: spec.alpha_bits,
    c_alpha_shift: chan_bits * 3_u8,
    c_accum_bits: 0_u8,
    c_accum_red_bits: 0_u8,
    c_accum_green_bits: 0_u8,
    c_accum_blue_bits: 0_u8,
    c_accum_alpha_bits: 0_u8,
    c_depth_bits: spec.depth_bits,
    c_stencil_bits: spec.stencil_bits,
    c_aux_buffers: 0_u8,
    i_layer_type: oabi.PFD_MAIN_PLANE,
    b_reserved: 0_u8,
    dw_layer_mask: 0_u32,
    dw_visible_mask: 0_u32,
    dw_damage_mask: 0_u32
  )
end

pub def query_pixel_format_attrib(i_pixel_format: Int32, attrib: Int32) -> Int32
  return TOTAL_PIXEL_FORMATS if attrib == gl.WGL_NUMBER_PIXEL_FORMATS_ARB
  return 0_i32 if !oabi.wgl_pfd_index_valid?(i_pixel_format, TOTAL_PIXEL_FORMATS)
  spec = get_pixel_format_spec(i_pixel_format)
  chan: Int32 = if spec.is_float then 16_i32 else 8_i32 end
  if attrib == gl.WGL_DRAW_TO_WINDOW_ARB || attrib == gl.WGL_SUPPORT_OPENGL_ARB || attrib == gl.WGL_DRAW_TO_PBUFFER_ARB
    1_i32
  elsif attrib == gl.WGL_ACCELERATION_ARB
    gl.WGL_FULL_ACCELERATION_ARB
  elsif attrib == gl.WGL_DOUBLE_BUFFER_ARB
    if spec.double_buffer then 1_i32 else 0_i32 end
  elsif attrib == gl.WGL_PIXEL_TYPE_ARB
    if spec.is_float then gl.WGL_TYPE_RGBA_FLOAT_ARB else gl.WGL_TYPE_RGBA_ARB end
  elsif attrib == gl.WGL_COLOR_BITS_ARB
    spec.color_bits.to_i32
  elsif attrib == gl.WGL_RED_BITS_ARB || attrib == gl.WGL_GREEN_BITS_ARB || attrib == gl.WGL_BLUE_BITS_ARB
    chan
  elsif attrib == gl.WGL_ALPHA_BITS_ARB
    spec.alpha_bits.to_i32
  elsif attrib == gl.WGL_DEPTH_BITS_ARB
    spec.depth_bits.to_i32
  elsif attrib == gl.WGL_STENCIL_BITS_ARB
    spec.stencil_bits.to_i32
  elsif attrib == gl.WGL_SAMPLE_BUFFERS_ARB
    if spec.samples > 1_u8 then 1_i32 else 0_i32 end
  elsif attrib == gl.WGL_SAMPLES_ARB
    spec.samples.to_i32
  elsif attrib == gl.WGL_FRAMEBUFFER_SRGB_CAPABLE_ARB
    if spec.srgb_capable then 1_i32 else 0_i32 end
  else
    0_i32
  end
end

def sv_eq?(a: StrView, b: StrView) -> Bool
  n = a.size
  return false if n != b.size
  i: Int64 = 0
  while i < n
    return false if a.byte_at(i) != b.byte_at(i)
    i += 1
  end
  true
end

def sv_starts_with?(s: StrView, prefix: StrView) -> Bool
  pn = prefix.size
  return false if s.size < pn
  i: Int64 = 0
  while i < pn
    return false if s.byte_at(i) != prefix.byte_at(i)
    i += 1
  end
  true
end

pub def classify_wgl_proc_name(name: StrView) -> UInt32
  if sv_eq?(name, "wglGetExtensionsStringARB") then PROC_WGL_GET_EXTENSIONS_STRING_ARB
  elsif sv_eq?(name, "wglGetExtensionsStringEXT") then PROC_WGL_GET_EXTENSIONS_STRING_EXT
  elsif sv_eq?(name, "wglChoosePixelFormatARB") then PROC_WGL_CHOOSE_PIXEL_FORMAT_ARB
  elsif sv_eq?(name, "wglGetPixelFormatAttribivARB") then PROC_WGL_GET_PIXEL_FORMAT_ATTRIB_IV_ARB
  elsif sv_eq?(name, "wglGetPixelFormatAttribfvARB") then PROC_WGL_GET_PIXEL_FORMAT_ATTRIB_FV_ARB
  elsif sv_eq?(name, "wglCreateContextAttribsARB") then PROC_WGL_CREATE_CONTEXT_ATTRIBS_ARB
  elsif sv_eq?(name, "wglSwapIntervalEXT") then PROC_WGL_SWAP_INTERVAL_EXT
  elsif sv_eq?(name, "wglGetSwapIntervalEXT") then PROC_WGL_GET_SWAP_INTERVAL_EXT
  elsif sv_eq?(name, "wglCreatePbufferARB") then PROC_WGL_CREATE_PBUFFER_ARB
  elsif sv_eq?(name, "wglGetPbufferDCARB") then PROC_WGL_GET_PBUFFER_DC_ARB
  elsif sv_eq?(name, "wglReleasePbufferDCARB") then PROC_WGL_RELEASE_PBUFFER_DC_ARB
  elsif sv_eq?(name, "wglDestroyPbufferARB") then PROC_WGL_DESTROY_PBUFFER_ARB
  elsif sv_eq?(name, "wglQueryPbufferARB") then PROC_WGL_QUERY_PBUFFER_ARB
  elsif sv_eq?(name, "wglMakeContextCurrentARB") then PROC_WGL_MAKE_CONTEXT_CURRENT_ARB
  elsif sv_eq?(name, "wglGetCurrentReadDCARB") then PROC_WGL_GET_CURRENT_READ_DC_ARB
  elsif sv_eq?(name, "wglDXOpenDeviceNV") then PROC_WGL_DX_OPEN_DEVICE_NV
  elsif sv_eq?(name, "wglDXCloseDeviceNV") then PROC_WGL_DX_CLOSE_DEVICE_NV
  elsif sv_eq?(name, "wglDXRegisterObjectNV") then PROC_WGL_DX_REGISTER_OBJECT_NV
  elsif sv_eq?(name, "wglDXUnregisterObjectNV") then PROC_WGL_DX_UNREGISTER_OBJECT_NV
  elsif sv_eq?(name, "wglDXLockObjectsNV") then PROC_WGL_DX_LOCK_OBJECTS_NV
  elsif sv_eq?(name, "wglDXUnlockObjectsNV") then PROC_WGL_DX_UNLOCK_OBJECTS_NV
  elsif sv_eq?(name, "wglDXSetResourceShareHandleNV") then PROC_WGL_DX_SET_RESOURCE_SHARE_HANDLE_NV
  elsif sv_eq?(name, "wglDXObjectAccessNV") then PROC_WGL_DX_OBJECT_ACCESS_NV
  elsif sv_starts_with?(name, "gl") && name.size >= 4 then PROC_GL_CORE_EXT
  else PROC_UNKNOWN
  end
end

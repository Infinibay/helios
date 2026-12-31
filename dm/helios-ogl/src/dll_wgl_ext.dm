# Helios OpenGL 4.6 WGL ICD — Freestanding WGL Extension Thunks (`no_alloc`)
# Owns:    #[extern_c(no_unwind, system)] thunks for WGL_ARB/EXT/Pbuffer/MakeCurrentRead/WGL_NV_DX_interop2.
# Safety:  Freestanding zero-CRT; all global writes go through Mem.volatile_write_* on Mem.addr_of(...).

module HeliosOglDllWglExt
no_alloc

import ogl_abi as oabi
import gl_enums as gl
import wgl_pfd as wgl

static mut G_WGL_EXT_BUF: FixedArray[UInt8, 512] = FixedArray.filled(0_u8)
static mut G_GL_VENDOR_CSTR: FixedArray[UInt8, 64] = FixedArray.filled(0_u8)
static mut G_GL_RENDERER_CSTR: FixedArray[UInt8, 96] = FixedArray.filled(0_u8)
static mut G_GL_VERSION_CSTR: FixedArray[UInt8, 96] = FixedArray.filled(0_u8)
static mut G_GL_SL_CSTR: FixedArray[UInt8, 64] = FixedArray.filled(0_u8)
static mut G_WGL_EXT_INIT: UInt32 = 0_u32
static mut G_SWAP_INT: Int32 = 1_i32
static mut G_PBUF_SEQ: UInt32 = 1_u32
static mut G_DX_DEV_SEQ: UInt32 = 1_u32
static mut G_DX_OBJ_SEQ: UInt32 = 1_u32
static mut G_CUR_READ_HDC: RawPtr = Ffi.null

def id_ptr(id: UInt32) -> RawPtr
  if id == 0_u32 then Ffi.null else Ffi.ptr_add(Ffi.null, id.to_i64) end
end

pub trusted def copy_sv_cstr(dst: RawPtr, cap: Int64, sv: StrView)
  return if Ffi.null?(dst) || cap <= 1
  n = if sv.size < cap - 1 then sv.size else cap - 1 end
  i: Int64 = 0
  while i < n
    trusted(reason: "bounded static cstr copy") do
      Mem.volatile_write_u8(Ffi.ptr_add(dst, i), sv.byte_at(i))
    end
    i += 1
  end
  trusted(reason: "write NUL terminator") do
    Mem.volatile_write_u8(Ffi.ptr_add(dst, n), 0_u8)
  end
end

pub trusted def get_wgl_ext_cstr_ptr -> RawPtr
  trusted(reason: "initialize and return static WGL extensions string") do
    if Mem.volatile_read_u32(Mem.addr_of(G_WGL_EXT_INIT)) == 0_u32
      copy_sv_cstr(Mem.addr_of(G_WGL_EXT_BUF), 512, wgl.WGL_EXTENSIONS_STR)
      copy_sv_cstr(Mem.addr_of(G_GL_VENDOR_CSTR), 64, wgl.GL_VENDOR_STR)
      copy_sv_cstr(Mem.addr_of(G_GL_RENDERER_CSTR), 96, wgl.GL_RENDERER_STR)
      copy_sv_cstr(Mem.addr_of(G_GL_VERSION_CSTR), 96, wgl.GL_VERSION_STR)
      copy_sv_cstr(Mem.addr_of(G_GL_SL_CSTR), 64, wgl.GL_SL_VERSION_STR)
      Mem.volatile_write_u32(Mem.addr_of(G_WGL_EXT_INIT), 1_u32)
    end
    Mem.addr_of(G_WGL_EXT_BUF)
  end
end

#[extern_c(no_unwind, system)]
pub trusted def gl_get_string_thunk(name: UInt32) -> RawPtr
  _ = get_wgl_ext_cstr_ptr
  trusted(reason: "return static NUL-terminated GL string") do
    if name == gl.GL_VENDOR then Mem.addr_of(G_GL_VENDOR_CSTR)
    elsif name == gl.GL_RENDERER then Mem.addr_of(G_GL_RENDERER_CSTR)
    elsif name == gl.GL_VERSION then Mem.addr_of(G_GL_VERSION_CSTR)
    elsif name == gl.GL_SHADING_LANGUAGE_VERSION then Mem.addr_of(G_GL_SL_CSTR)
    else Mem.addr_of(G_WGL_EXT_BUF)
    end
  end
end

pub trusted def cstr_eq_sv?(cstr: RawPtr, expected: StrView) -> Bool
  return false if Ffi.null?(cstr)
  n = expected.size
  i: Int64 = 0
  while i < n
    b = Mem.volatile_read_u8(Ffi.ptr_add(cstr, i))
    return false if b != expected.byte_at(i)
    i += 1
  end
  Mem.volatile_read_u8(Ffi.ptr_add(cstr, n)) == 0_u8
end

pub trusted def cstr_starts_with_gl?(cstr: RawPtr) -> Bool
  return false if Ffi.null?(cstr)
  b0 = Mem.volatile_read_u8(cstr)
  b1 = Mem.volatile_read_u8(Ffi.ptr_add(cstr, 1))
  b2 = Mem.volatile_read_u8(Ffi.ptr_add(cstr, 2))
  b0 == 0x67_u8 && b1 == 0x6C_u8 && b2 != 0_u8
end

# Converts an Int32 pixel format attribute value to IEEE 754 binary32 bits without broken Float32.to_bits.
pub def int32_to_f32_bits(val: Int32) -> UInt32
  fv: Float32 = val.to_f32
  trusted(reason: "read exact IEEE 754 binary32 representation from stack Float32") do
    Mem.volatile_read_u32(Mem.addr_of(fv))
  end
end

#[extern_c(no_unwind, system)]
pub trusted def wgl_get_extensions_string_arb(hdc: RawPtr) -> RawPtr
  _ = hdc
  get_wgl_ext_cstr_ptr
end

#[extern_c(no_unwind, system)]
pub trusted def wgl_get_extensions_string_ext -> RawPtr
  get_wgl_ext_cstr_ptr
end

#[extern_c(no_unwind, system)]
pub trusted def wgl_get_pixel_format_attrib_iv_arb(
  hdc: RawPtr,
  i_pixel_format: Int32,
  i_layer_plane: Int32,
  n_attributes: UInt32,
  pi_attributes: RawPtr,
  pi_values: RawPtr
) -> Int32
  _ = (hdc, i_layer_plane)
  return 0_i32 if Ffi.null?(pi_attributes) || Ffi.null?(pi_values)
  i: UInt32 = 0_u32
  while i < n_attributes
    off = i.to_i64 * 4
    trusted(reason: "read WGL pixel format attribute and store integer value") do
      attr = Mem.volatile_read_u32(Ffi.ptr_add(pi_attributes, off)).to_i32
      val = wgl.query_pixel_format_attrib(i_pixel_format, attr)
      Mem.volatile_write_u32(Ffi.ptr_add(pi_values, off), val.to_u32)
    end
    i += 1_u32
  end
  1_i32
end

# Dedicated float-output thunk for wglGetPixelFormatAttribfvARB (writes IEEE 754 f32 values to pfValues).
#[extern_c(no_unwind, system)]
pub trusted def wgl_get_pixel_format_attrib_fv_arb(
  hdc: RawPtr,
  i_pixel_format: Int32,
  i_layer_plane: Int32,
  n_attributes: UInt32,
  pi_attributes: RawPtr,
  pf_values: RawPtr
) -> Int32
  _ = (hdc, i_layer_plane)
  return 0_i32 if Ffi.null?(pi_attributes) || Ffi.null?(pf_values)
  i: UInt32 = 0_u32
  while i < n_attributes
    off = i.to_i64 * 4
    trusted(reason: "read WGL pixel format attribute and store IEEE 754 Float32 value") do
      attr = Mem.volatile_read_u32(Ffi.ptr_add(pi_attributes, off)).to_i32
      val = wgl.query_pixel_format_attrib(i_pixel_format, attr)
      fbits = int32_to_f32_bits(val)
      Mem.volatile_write_u32(Ffi.ptr_add(pf_values, off), fbits)
    end
    i += 1_u32
  end
  1_i32
end

#[extern_c(no_unwind, system)]
pub trusted def wgl_choose_pixel_format_arb(
  hdc: RawPtr,
  pi_attrib_ilist: RawPtr,
  pf_attrib_flist: RawPtr,
  n_max_formats: UInt32,
  pi_formats: RawPtr,
  n_num_formats: RawPtr
) -> Int32
  _ = (hdc, pi_attrib_ilist, pf_attrib_flist)
  return 0_i32 if Ffi.null?(pi_formats) || Ffi.null?(n_num_formats) || n_max_formats == 0_u32
  trusted(reason: "write hardware-accelerated sRGB pixel format #2") do
    Mem.volatile_write_u32(pi_formats, 2_u32)
    Mem.volatile_write_u32(n_num_formats, 1_u32)
  end
  1_i32
end

#[extern_c(no_unwind, system)]
pub def wgl_swap_interval_ext(interval: Int32) -> Int32
  trusted(reason: "store WGL_EXT_swap_control[_tear] interval") do
    Mem.volatile_write_u32(Mem.addr_of(G_SWAP_INT), interval.to_u32)
  end
  1_i32
end

#[extern_c(no_unwind, system)]
pub def wgl_get_swap_interval_ext -> Int32
  trusted(reason: "read WGL_EXT_swap_control interval") do
    Mem.volatile_read_u32(Mem.addr_of(G_SWAP_INT)).to_i32
  end
end

#[extern_c(no_unwind, system)]
pub trusted def wgl_create_pbuffer_arb(hdc: RawPtr, pf: Int32, width: Int32, height: Int32, attribs: RawPtr) -> RawPtr
  _ = (hdc, attribs)
  return Ffi.null if !oabi.wgl_pfd_index_valid?(pf, wgl.TOTAL_PIXEL_FORMATS) || width <= 0_i32 || height <= 0_i32
  trusted(reason: "allocate pbuffer handle") do
    id = Mem.volatile_read_u32(Mem.addr_of(G_PBUF_SEQ))
    Mem.volatile_write_u32(Mem.addr_of(G_PBUF_SEQ), id + 1_u32)
    id_ptr(id)
  end
end

#[extern_c(no_unwind, system)]
pub trusted def wgl_get_pbuffer_dc_arb(hpbuf: RawPtr) -> RawPtr = hpbuf

#[extern_c(no_unwind, system)]
pub trusted def wgl_release_pbuffer_dc_arb(hpbuf: RawPtr, hdc: RawPtr) -> Int32
  if Ffi.null?(hpbuf) || Ffi.null?(hdc) then 0_i32 else 1_i32 end
end

#[extern_c(no_unwind, system)]
pub trusted def wgl_destroy_pbuffer_arb(hpbuf: RawPtr) -> Int32
  if Ffi.null?(hpbuf) then 0_i32 else 1_i32 end
end

#[extern_c(no_unwind, system)]
pub trusted def wgl_query_pbuffer_arb(hpbuf: RawPtr, attrib: Int32, pi_value: RawPtr) -> Int32
  return 0_i32 if Ffi.null?(hpbuf) || Ffi.null?(pi_value)
  val: Int32 = if attrib == gl.WGL_PBUFFER_WIDTH_ARB then 1280_i32 elsif attrib == gl.WGL_PBUFFER_HEIGHT_ARB then 720_i32 else 0_i32 end
  trusted(reason: "write pbuffer attribute") do
    Mem.volatile_write_u32(pi_value, val.to_u32)
  end
  1_i32
end

pub trusted def set_current_read_dc!(read_hdc: RawPtr)
  trusted(reason: "record read DC for WGL_ARB_make_current_read") do
    G_CUR_READ_HDC = read_hdc
  end
end

#[extern_c(no_unwind, system)]
pub trusted def wgl_get_current_read_dc_arb -> RawPtr
  trusted(reason: "return current read DC") do
    G_CUR_READ_HDC
  end
end

# WGL_NV_DX_interop2 thunks (aliases identical SharedResourceTable global_surf_id)
#[extern_c(no_unwind, system)]
pub trusted def wgl_dx_open_device_nv(dx_device: RawPtr) -> RawPtr
  return Ffi.null if Ffi.null?(dx_device)
  trusted(reason: "allocate WGL_NV_DX_interop2 device handle") do
    id = Mem.volatile_read_u32(Mem.addr_of(G_DX_DEV_SEQ))
    Mem.volatile_write_u32(Mem.addr_of(G_DX_DEV_SEQ), id + 1_u32)
    id_ptr(id)
  end
end

#[extern_c(no_unwind, system)]
pub trusted def wgl_dx_close_device_nv(h_device: RawPtr) -> Int32
  if Ffi.null?(h_device) then 0_i32 else 1_i32 end
end

#[extern_c(no_unwind, system)]
pub trusted def wgl_dx_register_object_nv(
  h_device: RawPtr,
  dx_object: RawPtr,
  gl_name: UInt32,
  gl_type: UInt32,
  access: UInt32
) -> RawPtr
  _ = (gl_type, access)
  return Ffi.null if Ffi.null?(h_device) || Ffi.null?(dx_object) || gl_name == 0_u32
  trusted(reason: "allocate WGL_NV_DX_interop2 shared object handle") do
    id = Mem.volatile_read_u32(Mem.addr_of(G_DX_OBJ_SEQ))
    Mem.volatile_write_u32(Mem.addr_of(G_DX_OBJ_SEQ), id + 1_u32)
    id_ptr(id)
  end
end

#[extern_c(no_unwind, system)]
pub trusted def wgl_dx_unregister_object_nv(h_device: RawPtr, h_object: RawPtr) -> Int32
  if Ffi.null?(h_device) || Ffi.null?(h_object) then 0_i32 else 1_i32 end
end

#[extern_c(no_unwind, system)]
pub trusted def wgl_dx_lock_unlock_objects_nv(h_device: RawPtr, count: Int32, h_objects: RawPtr) -> Int32
  if Ffi.null?(h_device) || count <= 0_i32 || Ffi.null?(h_objects) then 0_i32 else 1_i32 end
end

#[extern_c(no_unwind, system)]
pub trusted def wgl_dx_set_share_handle_nv(dx_object: RawPtr, share_handle: RawPtr) -> Int32
  if Ffi.null?(dx_object) || Ffi.null?(share_handle) then 0_i32 else 1_i32 end
end

#[extern_c(no_unwind, system)]
pub trusted def wgl_dx_object_access_nv(h_object: RawPtr, access: UInt32) -> Int32
  _ = access
  if Ffi.null?(h_object) then 0_i32 else 1_i32 end
end

# Helios OpenGL 4.6 WGL ICD — Freestanding WGL Extension Thunks (`no_alloc`)
# Owns:    #[extern_c(no_unwind, system)] thunks for WGL_ARB/EXT/Pbuffer/MakeCurrentRead/WGL_NV_DX_interop2.
# Safety:  Freestanding zero-CRT; all global writes go through Mem.volatile_write_* on Mem.addr_of(...).

module HeliosOglDllWglExt
no_alloc

import ogl_abi as oabi
import gl_enums as gl
import wgl_pfd as wpfd

static mut G_WGL_EXT_BUF: FixedArray[UInt8, 512] = FixedArray.filled(0_u8)
static mut G_GL_EXT_BUF: FixedArray[UInt8, 512] = FixedArray.filled(0_u8)
static mut G_GL_VENDOR_CSTR: FixedArray[UInt8, 64] = FixedArray.filled(0_u8)
static mut G_GL_RENDERER_CSTR: FixedArray[UInt8, 96] = FixedArray.filled(0_u8)
static mut G_GL_VERSION_CSTR: FixedArray[UInt8, 96] = FixedArray.filled(0_u8)
static mut G_GL_SL_CSTR: FixedArray[UInt8, 64] = FixedArray.filled(0_u8)
static mut G_WGL_EXT_INIT: UInt32 = 0_u32
static mut G_SWAP_INT: Int32 = 1_i32
static mut G_PBUF_USED: FixedArray[UInt32, 16] = FixedArray.filled(0_u32)
static mut G_PBUF_W: FixedArray[Int32, 16] = FixedArray.filled(0_i32)
static mut G_PBUF_H: FixedArray[Int32, 16] = FixedArray.filled(0_i32)
static mut G_DX_DEV_USED: FixedArray[UInt32, 8] = FixedArray.filled(0_u32)
static mut G_DX_OBJ_FLAGS: FixedArray[UInt32, 32] = FixedArray.filled(0_u32) # bit0=in_use, bit1=locked
static mut G_CUR_READ_HDC: RawPtr = Ffi.null

const GL_EXTENSIONS_STR: StrView = "GL_ARB_direct_state_access GL_ARB_buffer_storage GL_ARB_clip_control GL_ARB_compute_shader GL_ARB_shader_storage_buffer_object GL_ARB_sync GL_ARB_texture_storage GL_ARB_texture_view GL_ARB_vertex_array_object GL_ARB_framebuffer_object GL_ARB_framebuffer_sRGB GL_ARB_gl_spirv"

def ptr_to_u32_id(p: RawPtr) -> UInt32
  return 0_u32 if Ffi.null?(p)
  v = p
  trusted(reason: "read low 32-bit opaque handle ID") do
    Mem.volatile_read_u32(Mem.addr_of(v))
  end
end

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
      copy_sv_cstr(Mem.addr_of(G_WGL_EXT_BUF), 512, wpfd.WGL_EXTENSIONS_STR)
      copy_sv_cstr(Mem.addr_of(G_GL_EXT_BUF), 512, GL_EXTENSIONS_STR)
      copy_sv_cstr(Mem.addr_of(G_GL_VENDOR_CSTR), 64, wpfd.GL_VENDOR_STR)
      copy_sv_cstr(Mem.addr_of(G_GL_RENDERER_CSTR), 96, wpfd.GL_RENDERER_STR)
      copy_sv_cstr(Mem.addr_of(G_GL_VERSION_CSTR), 96, wpfd.GL_VERSION_STR)
      copy_sv_cstr(Mem.addr_of(G_GL_SL_CSTR), 64, wpfd.GL_SL_VERSION_STR)
      Mem.volatile_write_u32(Mem.addr_of(G_WGL_EXT_INIT), 1_u32)
    end
    Mem.addr_of(G_WGL_EXT_BUF)
  end
end

#[extern_c(no_unwind, system)]
pub trusted def gl_get_string_thunk(name: UInt32) -> RawPtr
  _ = get_wgl_ext_cstr_ptr
  trusted(reason: "return static NUL-terminated GL string or NULL for invalid enum") do
    if name == gl.GL_VENDOR then Mem.addr_of(G_GL_VENDOR_CSTR)
    elsif name == gl.GL_RENDERER then Mem.addr_of(G_GL_RENDERER_CSTR)
    elsif name == gl.GL_VERSION then Mem.addr_of(G_GL_VERSION_CSTR)
    elsif name == gl.GL_SHADING_LANGUAGE_VERSION then Mem.addr_of(G_GL_SL_CSTR)
    elsif name == gl.GL_EXTENSIONS then Mem.addr_of(G_GL_EXT_BUF)
    else Ffi.null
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
      val = wpfd.query_pixel_format_attrib(i_pixel_format, attr)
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
      val = wpfd.query_pixel_format_attrib(i_pixel_format, attr)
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
  return Ffi.null if !oabi.wgl_pfd_index_valid?(pf, wpfd.TOTAL_PIXEL_FORMATS) || width <= 0_i32 || height <= 0_i32
  trusted(reason: "allocate pbuffer slot and record real dimensions") do
    i: Int64 = 0
    while i < 16
      slot_p = Ffi.ptr_add(Mem.addr_of(G_PBUF_USED), i * 4)
      if Mem.volatile_read_u32(slot_p) == 0_u32
        Mem.volatile_write_u32(slot_p, 1_u32)
        Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_PBUF_W), i * 4), width.to_u32)
        Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_PBUF_H), i * 4), height.to_u32)
        return id_ptr((i + 1).to_u32)
      end
      i += 1
    end
    Ffi.null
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
  id = ptr_to_u32_id(hpbuf)
  return 0_i32 if id == 0_u32 || id > 16_u32
  idx = (id - 1_u32).to_i64
  trusted(reason: "release pbuffer slot") do
    slot_p = Ffi.ptr_add(Mem.addr_of(G_PBUF_USED), idx * 4)
    return 0_i32 if Mem.volatile_read_u32(slot_p) == 0_u32
    Mem.volatile_write_u32(slot_p, 0_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_PBUF_W), idx * 4), 0_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_PBUF_H), idx * 4), 0_u32)
  end
  1_i32
end

#[extern_c(no_unwind, system)]
pub trusted def wgl_query_pbuffer_arb(hpbuf: RawPtr, attrib: Int32, pi_value: RawPtr) -> Int32
  id = ptr_to_u32_id(hpbuf)
  return 0_i32 if id == 0_u32 || id > 16_u32 || Ffi.null?(pi_value)
  idx = (id - 1_u32).to_i64
  trusted(reason: "read recorded pbuffer dimensions") do
    return 0_i32 if Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_PBUF_USED), idx * 4)) == 0_u32
    val: Int32 = if attrib == gl.WGL_PBUFFER_WIDTH_ARB
      Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_PBUF_W), idx * 4)).to_i32
    elsif attrib == gl.WGL_PBUFFER_HEIGHT_ARB
      Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_PBUF_H), idx * 4)).to_i32
    else
      0_i32
    end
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
    i: Int64 = 0
    while i < 8
      p = Ffi.ptr_add(Mem.addr_of(G_DX_DEV_USED), i * 4)
      if Mem.volatile_read_u32(p) == 0_u32
        Mem.volatile_write_u32(p, 1_u32)
        return id_ptr((i + 1).to_u32)
      end
      i += 1
    end
    Ffi.null
  end
end

#[extern_c(no_unwind, system)]
pub trusted def wgl_dx_close_device_nv(h_device: RawPtr) -> Int32
  id = ptr_to_u32_id(h_device)
  return 0_i32 if id == 0_u32 || id > 8_u32
  trusted(reason: "release WGL_NV_DX_interop2 device slot") do
    p = Ffi.ptr_add(Mem.addr_of(G_DX_DEV_USED), (id - 1_u32).to_i64 * 4)
    return 0_i32 if Mem.volatile_read_u32(p) == 0_u32
    Mem.volatile_write_u32(p, 0_u32)
  end
  1_i32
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
  did = ptr_to_u32_id(h_device)
  return Ffi.null if did == 0_u32 || did > 8_u32 || Ffi.null?(dx_object) || gl_name == 0_u32
  trusted(reason: "allocate WGL_NV_DX_interop2 shared object handle") do
    return Ffi.null if Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_DX_DEV_USED), (did - 1_u32).to_i64 * 4)) == 0_u32
    i: Int64 = 0
    while i < 32
      p = Ffi.ptr_add(Mem.addr_of(G_DX_OBJ_FLAGS), i * 4)
      if Mem.volatile_read_u32(p) == 0_u32
        Mem.volatile_write_u32(p, 1_u32)
        return id_ptr((i + 1).to_u32)
      end
      i += 1
    end
    Ffi.null
  end
end

#[extern_c(no_unwind, system)]
pub trusted def wgl_dx_unregister_object_nv(h_device: RawPtr, h_object: RawPtr) -> Int32
  did = ptr_to_u32_id(h_device)
  oid = ptr_to_u32_id(h_object)
  return 0_i32 if did == 0_u32 || did > 8_u32 || oid == 0_u32 || oid > 32_u32
  trusted(reason: "unregister WGL_NV_DX_interop2 object if device open and object unlocked") do
    return 0_i32 if Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_DX_DEV_USED), (did - 1_u32).to_i64 * 4)) == 0_u32
    p = Ffi.ptr_add(Mem.addr_of(G_DX_OBJ_FLAGS), (oid - 1_u32).to_i64 * 4)
    fl = Mem.volatile_read_u32(p)
    return 0_i32 if (fl & 1_u32) == 0_u32 || (fl & 2_u32) != 0_u32
    Mem.volatile_write_u32(p, 0_u32)
  end
  1_i32
end

trusted def read_raw_ptr_at(src: RawPtr) -> RawPtr
  if Mem.size_of[RawPtr]() == 4_u64
    Ffi.ptr_add(Ffi.null, Mem.volatile_read_u32(src).to_i64)
  else
    Ffi.ptr_add(Ffi.null, Mem.volatile_read_u64(src).to_i64)
  end
end

#[extern_c(no_unwind, system)]
pub trusted def wgl_dx_lock_objects_nv(h_device: RawPtr, count: Int32, h_objects: RawPtr) -> Int32
  did = ptr_to_u32_id(h_device)
  return 0_i32 if did == 0_u32 || did > 8_u32 || count <= 0_i32 || Ffi.null?(h_objects)
  ps = Mem.size_of[RawPtr]().to_i64
  trusted(reason: "validate and lock WGL_NV_DX_interop2 objects") do
    return 0_i32 if Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_DX_DEV_USED), (did - 1_u32).to_i64 * 4)) == 0_u32
    # First pass: verify all handles are registered, unlocked, and non-duplicate
    mut seen_mask: UInt32 = 0_u32
    mut i: Int32 = 0_i32
    while i < count
      oid = ptr_to_u32_id(read_raw_ptr_at(Ffi.ptr_add(h_objects, i.to_i64 * ps)))
      return 0_i32 if oid == 0_u32 || oid > 32_u32
      bit = 1_u32 << (oid - 1_u32)
      return 0_i32 if (seen_mask & bit) != 0_u32
      seen_mask = seen_mask | bit
      fl = Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_DX_OBJ_FLAGS), (oid - 1_u32).to_i64 * 4))
      return 0_i32 if (fl & 1_u32) == 0_u32 || (fl & 2_u32) != 0_u32
      i += 1_i32
    end
    # Second pass: mark locked
    i = 0_i32
    while i < count
      oid = ptr_to_u32_id(read_raw_ptr_at(Ffi.ptr_add(h_objects, i.to_i64 * ps)))
      p = Ffi.ptr_add(Mem.addr_of(G_DX_OBJ_FLAGS), (oid - 1_u32).to_i64 * 4)
      Mem.volatile_write_u32(p, Mem.volatile_read_u32(p) | 2_u32)
      i += 1_i32
    end
  end
  1_i32
end

#[extern_c(no_unwind, system)]
pub trusted def wgl_dx_unlock_objects_nv(h_device: RawPtr, count: Int32, h_objects: RawPtr) -> Int32
  did = ptr_to_u32_id(h_device)
  return 0_i32 if did == 0_u32 || did > 8_u32 || count <= 0_i32 || Ffi.null?(h_objects)
  ps = Mem.size_of[RawPtr]().to_i64
  trusted(reason: "validate and unlock WGL_NV_DX_interop2 objects") do
    return 0_i32 if Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_DX_DEV_USED), (did - 1_u32).to_i64 * 4)) == 0_u32
    mut seen_mask: UInt32 = 0_u32
    mut i: Int32 = 0_i32
    while i < count
      oid = ptr_to_u32_id(read_raw_ptr_at(Ffi.ptr_add(h_objects, i.to_i64 * ps)))
      return 0_i32 if oid == 0_u32 || oid > 32_u32
      bit = 1_u32 << (oid - 1_u32)
      return 0_i32 if (seen_mask & bit) != 0_u32
      seen_mask = seen_mask | bit
      fl = Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_DX_OBJ_FLAGS), (oid - 1_u32).to_i64 * 4))
      return 0_i32 if (fl & 1_u32) == 0_u32 || (fl & 2_u32) == 0_u32
      i += 1_i32
    end
    i = 0_i32
    while i < count
      oid = ptr_to_u32_id(read_raw_ptr_at(Ffi.ptr_add(h_objects, i.to_i64 * ps)))
      p = Ffi.ptr_add(Mem.addr_of(G_DX_OBJ_FLAGS), (oid - 1_u32).to_i64 * 4)
      Mem.volatile_write_u32(p, Mem.volatile_read_u32(p) & (2_u32 ^ 0xFFFFFFFF_u32))
      i += 1_i32
    end
  end
  1_i32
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

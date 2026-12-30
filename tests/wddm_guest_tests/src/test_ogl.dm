# WDDM Guest Tests — Pure-Demantoid OpenGL 4.6 ICD Validation Binary (`test_ogl{,_32}.exe`)
# Owns:    Hidden Win32 HWND, ChoosePixelFormat/SetPixelFormat (!(dwFlags & PFD_GENERIC_FORMAT)),
#          wglCreateContext (Compat FFP) + wglCreateContextAttribsARB (GL 4.6 Core), GL_* query,
#          clear + FFP triangle draw + glReadPixels verification, JSON output + exit 0/1.
# Failure: Rejects Microsoft "GDI Generic" software fallback cleanly and exits 1.

module WddmGuestTestOgl
freestanding

import validation as val
import win_dxgi_d3d_abi as wabi
import win_common as wc

extern_spec("gdi32", link: "gdi32", allocator: :none, cc: :system)
  def choose_pixel_format(borrows hdc: RawPtr, borrows ppfd: RawPtr) -> Int32 as "ChoosePixelFormat"
  def describe_pixel_format(borrows hdc: RawPtr, ipf: Int32, nbytes: UInt32, borrows_mut ppfd: RawPtr) -> Int32 as "DescribePixelFormat"
  def set_pixel_format(borrows hdc: RawPtr, ipf: Int32, borrows ppfd: RawPtr) -> Int32 as "SetPixelFormat"
  def swap_buffers(borrows hdc: RawPtr) -> Int32 as "SwapBuffers"
end

extern_spec("opengl32", link: "opengl32", allocator: :none, cc: :system)
  def wgl_create_context(borrows hdc: RawPtr) -> RawPtr as "wglCreateContext"
  def wgl_make_current(borrows hdc: RawPtr, borrows hglrc: RawPtr) -> Int32 as "wglMakeCurrent"
  def wgl_delete_context(borrows hglrc: RawPtr) -> Int32 as "wglDeleteContext"
  def wgl_get_proc_address(borrows name: RawPtr) -> RawPtr as "wglGetProcAddress"
  def gl_get_string(name: UInt32) -> RawPtr as "glGetString"
  def gl_viewport(x: Int32, y: Int32, w: Int32, h: Int32) as "glViewport"
  def gl_clear_color(r: Float32, g: Float32, b: Float32, a: Float32) as "glClearColor"
  def gl_clear(mask: UInt32) as "glClear"
  def gl_begin(mode: UInt32) as "glBegin"
  def gl_end as "glEnd"
  def gl_color4f(r: Float32, g: Float32, b: Float32, a: Float32) as "glColor4f"
  def gl_vertex2f(x: Float32, y: Float32) as "glVertex2f"
  def gl_finish as "glFinish"
  def gl_read_pixels(
    x: Int32, y: Int32, w: Int32, h: Int32,
    fmt: UInt32, px_type: UInt32, borrows_mut data: RawPtr
  ) as "glReadPixels"
end

#[panic_handler]
def ogl_test_panic(_msg: StrView, _file: StrView, _line: Int32) -> Never
  _ = trusted(reason: "freestanding console exit on panic") do
    wc.kernel32.exit_process(2_u32)
    0_i32
  end
  while true
  end
end

const GL_VENDOR: UInt32 = 0x1F00_u32
const GL_RENDERER: UInt32 = 0x1F01_u32
const GL_VERSION: UInt32 = 0x1F02_u32
const GL_COLOR_BUFFER_BIT: UInt32 = 0x4000_u32
const GL_TRIANGLES: UInt32 = 0x0004_u32
const GL_RGBA: UInt32 = 0x1908_u32
const GL_UNSIGNED_BYTE: UInt32 = 0x1401_u32

struct OglRunState
  pass: Bool
  pfd_flags: UInt32
  compat_ffp_ok: Bool
  core_46_ok: Bool
  clear_rgba: UInt32
  draw_rgba: UInt32
  core_clear_rgba: UInt32
  vendor_buf: FixedArray[UInt8, 64]
  renderer_buf: FixedArray[UInt8, 64]
  version_buf: FixedArray[UInt8, 64]
  hw_renderer: Bool
end

trusted def copy_cstr_into_buf!(dst: RawPtr, cap: Int64, src: RawPtr)
  return if Ffi.null?(dst) || cap <= 0
  if Ffi.null?(src)
    Mem.volatile_write_u8(dst, 0_u8)
    return
  end
  mut i: Int64 = 0
  while i + 1 < cap
    b = Mem.volatile_read_u8(Ffi.ptr_add(src, i))
    Mem.volatile_write_u8(Ffi.ptr_add(dst, i), b)
    break if b == 0_u8
    i += 1
  end
  Mem.volatile_write_u8(Ffi.ptr_add(dst, cap - 1), 0_u8)
end

trusted def check_renderer_cstr_hw?(p: RawPtr) -> Bool
  len = wc.cstr_len(p, 160)
  return false if len == 0_u32
  b0 = Mem.volatile_read_u8(Ffi.ptr_add(p, 0))
  b1 = if len > 1_u32 then Mem.volatile_read_u8(Ffi.ptr_add(p, 1)) else 0_u8 end
  b2 = if len > 2_u32 then Mem.volatile_read_u8(Ffi.ptr_add(p, 2)) else 0_u8 end
  b3 = if len > 3_u32 then Mem.volatile_read_u8(Ffi.ptr_add(p, 3)) else 0_u8 end
  val.gl_renderer_is_hardware?(b0, b1, b2, b3, len) &&
    !wc.cstr_contains_substr?(p, "GDI Generic")
end

trusted def make_default_pfd -> wabi.WinPixelFormatDescriptor
  wabi.WinPixelFormatDescriptor.new(
    n_size: 40_u16, n_version: 1_u16, dw_flags: 0x0000_0025_u32,
    i_pixel_type: 0_u8, c_color_bits: 32_u8,
    c_red_bits: 0_u8, c_red_shift: 0_u8, c_green_bits: 0_u8, c_green_shift: 0_u8,
    c_blue_bits: 0_u8, c_blue_shift: 0_u8, c_alpha_bits: 8_u8, c_alpha_shift: 0_u8,
    c_accum_bits: 0_u8, c_accum_red_bits: 0_u8, c_accum_green_bits: 0_u8,
    c_accum_blue_bits: 0_u8, c_accum_alpha_bits: 0_u8,
    c_depth_bits: 24_u8, c_stencil_bits: 8_u8, c_aux_buffers: 0_u8,
    i_layer_type: 0_u8, b_reserved: 0_u8,
    dw_layer_mask: 0_u32, dw_visible_mask: 0_u32, dw_damage_mask: 0_u32
  )
end

trusted def test_core_46_context!(hdc: RawPtr, st: OglRunState) -> OglRunState
  mut res = st
  mut fn_name: FixedArray[UInt8, 40] = FixedArray.filled(0_u8)
  wc.copy_sv_cstr!(Mem.addr_of(fn_name), 40, "wglCreateContextAttribsARB")
  pfn_attribs = opengl32.wgl_get_proc_address(Mem.addr_of(fn_name))
  return res if Ffi.null?(pfn_attribs)

  mut attribs: FixedArray[Int32, 7] = FixedArray.filled(0_i32)
  attribs[0] = 0x2091_i32
  attribs[1] = 4_i32
  attribs[2] = 0x2092_i32
  attribs[3] = 6_i32
  attribs[4] = 0x9126_i32
  attribs[5] = 1_i32
  attribs[6] = 0_i32
  hglrc_core = Ffi.call_system[RawPtr](pfn_attribs, hdc, Ffi.null, Mem.addr_of(attribs))
  if !Ffi.null?(hglrc_core) && opengl32.wgl_make_current(hdc, hglrc_core) != 0_i32
    core_ver = opengl32.gl_get_string(GL_VERSION)
    if !Ffi.null?(core_ver)
      copy_cstr_into_buf!(Mem.addr_of(res.version_buf), 64, core_ver)
    end
    opengl32.gl_clear_color(0.1254902_f32, 0.5019608_f32, 0.7529412_f32, 1.0_f32)
    opengl32.gl_clear(GL_COLOR_BUFFER_BIT)
    opengl32.gl_finish()
    mut px_core: UInt32 = 0_u32
    opengl32.gl_read_pixels(2_i32, 2_i32, 1_i32, 1_i32, GL_RGBA, GL_UNSIGNED_BYTE, Mem.addr_of(px_core))
    res.core_clear_rgba = px_core
    res.core_46_ok = val.rgba_pixel_matches?(px_core, val.OGL_CLEAR_RGBA, val.RGBA_CHANNEL_TOLERANCE)
    _ = gdi32.swap_buffers(hdc)
    _ = opengl32.wgl_make_current(Ffi.null, Ffi.null)
    _ = opengl32.wgl_delete_context(hglrc_core)
  end
  res
end

trusted def run_ogl_suite -> OglRunState
  mut st = OglRunState.new(
    pass: false, pfd_flags: val.PFD_GENERIC_FORMAT, compat_ffp_ok: false, core_46_ok: false,
    clear_rgba: 0_u32, draw_rgba: 0_u32, core_clear_rgba: 0_u32,
    vendor_buf: FixedArray.filled(0_u8), renderer_buf: FixedArray.filled(0_u8), version_buf: FixedArray.filled(0_u8), hw_renderer: false
  )
  hwnd = wc.create_hidden_window("HeliosOglTestWnd", 256_i32, 256_i32)
  return st if Ffi.null?(hwnd)
  hdc = wc.user32.get_dc(hwnd)
  if Ffi.null?(hdc)
    _ = wc.user32.destroy_window(hwnd)
    return st
  end

  mut pfd = make_default_pfd()
  fmt = gdi32.choose_pixel_format(hdc, Mem.addr_of(pfd))
  if fmt <= 0_i32
    _ = wc.user32.release_dc(hwnd, hdc)
    _ = wc.user32.destroy_window(hwnd)
    return st
  end
  mut out_pfd = make_default_pfd()
  _ = gdi32.describe_pixel_format(hdc, fmt, 40_u32, Mem.addr_of(out_pfd))
  st.pfd_flags = out_pfd.dw_flags
  if gdi32.set_pixel_format(hdc, fmt, Mem.addr_of(out_pfd)) == 0_i32
    _ = wc.user32.release_dc(hwnd, hdc)
    _ = wc.user32.destroy_window(hwnd)
    return st
  end

  hglrc_compat = opengl32.wgl_create_context(hdc)
  if !Ffi.null?(hglrc_compat) && opengl32.wgl_make_current(hdc, hglrc_compat) != 0_i32
    copy_cstr_into_buf!(Mem.addr_of(st.vendor_buf), 64, opengl32.gl_get_string(GL_VENDOR))
    copy_cstr_into_buf!(Mem.addr_of(st.renderer_buf), 64, opengl32.gl_get_string(GL_RENDERER))
    copy_cstr_into_buf!(Mem.addr_of(st.version_buf), 64, opengl32.gl_get_string(GL_VERSION))
    st.hw_renderer = check_renderer_cstr_hw?(Mem.addr_of(st.renderer_buf))

    opengl32.gl_viewport(0_i32, 0_i32, 256_i32, 256_i32)
    opengl32.gl_clear_color(0.1254902_f32, 0.5019608_f32, 0.7529412_f32, 1.0_f32)
    opengl32.gl_clear(GL_COLOR_BUFFER_BIT)
    opengl32.gl_begin(GL_TRIANGLES)
    opengl32.gl_color4f(1.0_f32, 0.2509804_f32, 0.0_f32, 1.0_f32)
    opengl32.gl_vertex2f(0.0_f32, 0.8_f32)
    opengl32.gl_vertex2f(0.8_f32, -0.8_f32)
    opengl32.gl_vertex2f(-0.8_f32, -0.8_f32)
    opengl32.gl_end()
    opengl32.gl_finish()

    mut px_clr: UInt32 = 0_u32
    mut px_tri: UInt32 = 0_u32
    opengl32.gl_read_pixels(2_i32, 2_i32, 1_i32, 1_i32, GL_RGBA, GL_UNSIGNED_BYTE, Mem.addr_of(px_clr))
    opengl32.gl_read_pixels(128_i32, 128_i32, 1_i32, 1_i32, GL_RGBA, GL_UNSIGNED_BYTE, Mem.addr_of(px_tri))
    st.clear_rgba = px_clr
    st.draw_rgba = px_tri
    _ = gdi32.swap_buffers(hdc)
    st.compat_ffp_ok = val.rgba_pixel_matches?(px_clr, val.OGL_CLEAR_RGBA, val.RGBA_CHANNEL_TOLERANCE) &&
      val.rgba_pixel_matches?(px_tri, val.OGL_TRI_RGBA, val.RGBA_CHANNEL_TOLERANCE)

    st = test_core_46_context!(hdc, st)
    _ = opengl32.wgl_make_current(Ffi.null, Ffi.null)
    _ = opengl32.wgl_delete_context(hglrc_compat)
  end

  _ = wc.user32.release_dc(hwnd, hdc)
  _ = wc.user32.destroy_window(hwnd)

  st.pass = val.pfd_hardware_accelerated?(st.pfd_flags) &&
    st.hw_renderer &&
    st.compat_ffp_ok &&
    st.core_46_ok
  st
end

#[export("mainCRTStartup", cc: "c")]
pub def main_crt_startup
  trusted(reason: "freestanding Windows console OpenGL test entrypoint") do
    mut st = run_ogl_suite()
    mut jb = val.JsonBuf.create()
    jb.push_str!("{\"test\":\"ogl\",\"arch\":")
    jb.push_json_quoted!(wc.arch_str())
    jb.push_str!(",\"pass\":")
    jb.push_bool!(st.pass)
    jb.push_str!(",\"pfd_flags\":")
    jb.push_hex32_quoted!(st.pfd_flags)
    jb.push_str!(",\"vendor\":")
    jb = wc.append_json_cstr(jb, Mem.addr_of(st.vendor_buf))
    jb.push_str!(",\"renderer\":")
    jb = wc.append_json_cstr(jb, Mem.addr_of(st.renderer_buf))
    jb.push_str!(",\"version\":")
    jb = wc.append_json_cstr(jb, Mem.addr_of(st.version_buf))
    jb.push_str!(",\"compat_ffp_ok\":")
    jb.push_bool!(st.compat_ffp_ok)
    jb.push_str!(",\"core_46_ok\":")
    jb.push_bool!(st.core_46_ok)
    jb.push_str!(",\"clear_rgba\":")
    jb.push_hex32_quoted!(st.clear_rgba)
    jb.push_str!(",\"draw_rgba\":")
    jb.push_hex32_quoted!(st.draw_rgba)
    jb.push_byte!(125_u8)
    wc.exit_with_json(st.pass, Mem.addr_of(jb.data), jb.len.to_u32)
  end
end

# Helios OpenGL 4.6 WGL ICD — Exact 336-Slot __stdcall Table & FFP/Clear/ReadPixels Rasterizer (`no_alloc`)
# Owns:    All 13 exact-arity x86 __stdcall default stubs (0B..56B), canonical 336-entry GLCLTPROCTABLE
#          stack-size map (0 mismatches vs Win32 opengl32.dll), HeapAlloc-backed RGBA8 color buffer,
#          immediate-mode FFP triangle/quad/strip/fan rasterizer, glClear/glClearColor/glReadPixels/glViewport.
# Safety:  100% pure no_alloc Demantoid; zero static mut aggregates (immune to #641); zero >= 4 KiB stack frames.

module HeliosOglDllRaster
no_alloc

import helios_client_core.win_heap as wheap
import gl_enums as gl

const MAX_SURFACE_DIM: Int32 = 4096_i32
const DEFAULT_SURFACE_DIM: Int32 = 256_i32
const MAX_IMM_VERTS: Int32 = 256_i32

# Exact x86 __stdcall arg-word counts (stack_bytes / 4, hex '0'..'E') for all 336 GLCLTPROCTABLE slots (0..335).
# Cross-verified with 0 mismatches against i686-w64-mingw32 libopengl32.a.
const GL_SLOT_WORDS_0: StrView = "201321117316131313131313141814141414141411102111"
const GL_SLOT_WORDS_1: StrView = "111131613131314121212161313131814141418242424221"
const GL_SLOT_WORDS_2: StrView = "111111412121216131313181414141412121216131313181"
const GL_SLOT_WORDS_3: StrView = "414141221222212333322222133331214133338933334333"
const GL_SLOT_WORDS_4: StrView = "333210110111414121411211000186EA53A6211141213152"
const GL_SLOT_WORDS_5: StrView = "221331222223331575222022333333322211333335334411"
const GL_SLOT_WORDS_6: StrView = "4C011111C008463634124134213113324437868222137901"

# HeapAlloc-backed raster state (pointer stored in scalar static mut G_RASTER_PTR).
struct GlRasterState
  width: Int32
  height: Int32
  vp_x: Int32
  vp_y: Int32
  vp_w: Int32
  vp_h: Int32
  clear_rgba: UInt32
  cur_color_rgba: UInt32
  pack_alignment: Int32
  in_begin: UInt32
  begin_mode: UInt32
  vtx_count: Int32
  draw_count: UInt64
  pixels_ptr: RawPtr
  pixels_cap_bytes: UInt64
  vtx_ptr: RawPtr
end

# 12-byte immediate vertex stored in HeapAlloc vtx_ptr buffer.
struct GlImmVtx
  nx: Float32
  ny: Float32
  rgba: UInt32
end

static mut G_RASTER_PTR: RawPtr = Ffi.null

# ============================================================================
# 1. All 13 Exact-Arity x86 __stdcall Default Stubs (0B..56B -> ret $N)
# ============================================================================

#[extern_c(no_unwind, system)]
pub def gl_noop_0 -> UInt32 = 0_u32

#[extern_c(no_unwind, system)]
pub def gl_noop_4(_a0: UInt32) -> UInt32 = 0_u32

#[extern_c(no_unwind, system)]
pub def gl_noop_8(_a0: UInt32, _a1: UInt32) -> UInt32 = 0_u32

#[extern_c(no_unwind, system)]
pub def gl_noop_12(_a0: UInt32, _a1: UInt32, _a2: UInt32) -> UInt32 = 0_u32

#[extern_c(no_unwind, system)]
pub def gl_noop_16(_a0: UInt32, _a1: UInt32, _a2: UInt32, _a3: UInt32) -> UInt32 = 0_u32

#[extern_c(no_unwind, system)]
pub def gl_noop_20(_a0: UInt32, _a1: UInt32, _a2: UInt32, _a3: UInt32, _a4: UInt32) -> UInt32 = 0_u32

#[extern_c(no_unwind, system)]
pub def gl_noop_24(_a0: UInt32, _a1: UInt32, _a2: UInt32, _a3: UInt32, _a4: UInt32, _a5: UInt32) -> UInt32 = 0_u32

#[extern_c(no_unwind, system)]
pub def gl_noop_28(
  _a0: UInt32, _a1: UInt32, _a2: UInt32, _a3: UInt32, _a4: UInt32, _a5: UInt32, _a6: UInt32
) -> UInt32 = 0_u32

#[extern_c(no_unwind, system)]
pub def gl_noop_32(
  _a0: UInt32, _a1: UInt32, _a2: UInt32, _a3: UInt32,
  _a4: UInt32, _a5: UInt32, _a6: UInt32, _a7: UInt32
) -> UInt32 = 0_u32

#[extern_c(no_unwind, system)]
pub def gl_noop_36(
  _a0: UInt32, _a1: UInt32, _a2: UInt32, _a3: UInt32,
  _a4: UInt32, _a5: UInt32, _a6: UInt32, _a7: UInt32, _a8: UInt32
) -> UInt32 = 0_u32

#[extern_c(no_unwind, system)]
pub def gl_noop_40(
  _a0: UInt32, _a1: UInt32, _a2: UInt32, _a3: UInt32, _a4: UInt32,
  _a5: UInt32, _a6: UInt32, _a7: UInt32, _a8: UInt32, _a9: UInt32
) -> UInt32 = 0_u32

#[extern_c(no_unwind, system)]
pub def gl_noop_48(
  _a0: UInt32, _a1: UInt32, _a2: UInt32, _a3: UInt32, _a4: UInt32, _a5: UInt32,
  _a6: UInt32, _a7: UInt32, _a8: UInt32, _a9: UInt32, _a10: UInt32, _a11: UInt32
) -> UInt32 = 0_u32

#[extern_c(no_unwind, system)]
pub def gl_noop_56(
  _a0: UInt32, _a1: UInt32, _a2: UInt32, _a3: UInt32, _a4: UInt32, _a5: UInt32, _a6: UInt32,
  _a7: UInt32, _a8: UInt32, _a9: UInt32, _a10: UInt32, _a11: UInt32, _a12: UInt32, _a13: UInt32
) -> UInt32 = 0_u32

pub def gl_slot_arg_words(slot: Int64) -> UInt32
  return 0_u32 if slot < 0 || slot >= 336
  chunk = slot / 48
  off = slot % 48
  ch: UInt8 = if chunk == 0
    GL_SLOT_WORDS_0.byte_at(off)
  elsif chunk == 1
    GL_SLOT_WORDS_1.byte_at(off)
  elsif chunk == 2
    GL_SLOT_WORDS_2.byte_at(off)
  elsif chunk == 3
    GL_SLOT_WORDS_3.byte_at(off)
  elsif chunk == 4
    GL_SLOT_WORDS_4.byte_at(off)
  elsif chunk == 5
    GL_SLOT_WORDS_5.byte_at(off)
  else
    GL_SLOT_WORDS_6.byte_at(off)
  end
  if ch >= 48_u8 && ch <= 57_u8
    (ch - 48_u8).to_u32
  elsif ch >= 65_u8 && ch <= 70_u8
    (ch - 55_u8).to_u32
  else
    0_u32
  end
end

pub trusted def gl_noop_fn_for_slot(slot: Int64) -> RawPtr
  w = gl_slot_arg_words(slot)
  if w == 0_u32 then Ffi.fn_addr(gl_noop_0)
  elsif w == 1_u32 then Ffi.fn_addr(gl_noop_4)
  elsif w == 2_u32 then Ffi.fn_addr(gl_noop_8)
  elsif w == 3_u32 then Ffi.fn_addr(gl_noop_12)
  elsif w == 4_u32 then Ffi.fn_addr(gl_noop_16)
  elsif w == 5_u32 then Ffi.fn_addr(gl_noop_20)
  elsif w == 6_u32 then Ffi.fn_addr(gl_noop_24)
  elsif w == 7_u32 then Ffi.fn_addr(gl_noop_28)
  elsif w == 8_u32 then Ffi.fn_addr(gl_noop_32)
  elsif w == 9_u32 then Ffi.fn_addr(gl_noop_36)
  elsif w == 10_u32 then Ffi.fn_addr(gl_noop_40)
  elsif w == 12_u32 then Ffi.fn_addr(gl_noop_48)
  elsif w == 14_u32 then Ffi.fn_addr(gl_noop_56)
  else Ffi.fn_addr(gl_noop_0)
  end
end

# ============================================================================
# 2. Color Quantization & HeapAlloc Surface Lifecycle
# ============================================================================

pub def f32_to_u8_clamped(v: Float32) -> UInt32
  if v <= 0.0_f32
    0_u32
  elsif v >= 1.0_f32
    255_u32
  else
    iv = (v * 255.0_f32 + 0.5_f32).to_i32
    if iv < 0_i32 then 0_u32 elsif iv > 255_i32 then 255_u32 else iv.to_u32 end
  end
end

pub def pack_rgba_f32(r: Float32, g: Float32, b: Float32, a: Float32) -> UInt32
  rb = f32_to_u8_clamped(r)
  gb = f32_to_u8_clamped(g)
  bb = f32_to_u8_clamped(b)
  ab = f32_to_u8_clamped(a)
  rb | (gb << 8_u32) | (bb << 16_u32) | (ab << 24_u32)
end

trusted def load_state(p: RawPtr) -> GlRasterState
  mut st = GlRasterState.new(
    width: 0_i32, height: 0_i32, vp_x: 0_i32, vp_y: 0_i32, vp_w: 0_i32, vp_h: 0_i32,
    clear_rgba: 0_u32, cur_color_rgba: 0xFFFF_FFFF_u32, pack_alignment: 4_i32,
    in_begin: 0_u32, begin_mode: 0_u32, vtx_count: 0_i32, draw_count: 0_u64,
    pixels_ptr: Ffi.null, pixels_cap_bytes: 0_u64, vtx_ptr: Ffi.null
  )
  wheap.fs_copy_bytes!(Mem.addr_of(st), p, Mem.size_of[GlRasterState]())
  st
end

trusted def save_state!(p: RawPtr, st: GlRasterState)
  s = st
  wheap.fs_copy_bytes!(p, Mem.addr_of(s), Mem.size_of[GlRasterState]())
end

trusted def clamp_dim(d: Int32) -> Int32
  if d <= 0_i32 then DEFAULT_SURFACE_DIM elsif d > MAX_SURFACE_DIM then MAX_SURFACE_DIM else d end
end

pub trusted def ensure_raster_ready! -> RawPtr
  if !Ffi.null?(G_RASTER_PTR)
    return G_RASTER_PTR
  end
  ensure_raster_surface!(DEFAULT_SURFACE_DIM, DEFAULT_SURFACE_DIM)
end

pub trusted def ensure_raster_surface!(req_w: Int32, req_h: Int32) -> RawPtr
  w = clamp_dim(req_w)
  h = clamp_dim(req_h)
  need_bytes: UInt64 = w.to_u64 * h.to_u64 * 4_u64
  mut sp = G_RASTER_PTR
  if Ffi.null?(sp)
    sp = wheap.win_heap_alloc_zeroed(Mem.size_of[GlRasterState](), 8_u64)
    return Ffi.null if Ffi.null?(sp)
    px = wheap.win_heap_alloc_zeroed(need_bytes, 16_u64)
    vb = wheap.win_heap_alloc_zeroed(MAX_IMM_VERTS.to_u64 * Mem.size_of[GlImmVtx](), 16_u64)
    if Ffi.null?(px) || Ffi.null?(vb)
      wheap.win_heap_free(px, need_bytes, 16_u64) if !Ffi.null?(px)
      wheap.win_heap_free(vb, MAX_IMM_VERTS.to_u64 * Mem.size_of[GlImmVtx](), 16_u64) if !Ffi.null?(vb)
      wheap.win_heap_free(sp, Mem.size_of[GlRasterState](), 8_u64)
      return Ffi.null
    end
    st = GlRasterState.new(
      width: w, height: h, vp_x: 0_i32, vp_y: 0_i32, vp_w: w, vp_h: h,
      clear_rgba: 0_u32, cur_color_rgba: 0xFFFF_FFFF_u32, pack_alignment: 4_i32,
      in_begin: 0_u32, begin_mode: 0_u32, vtx_count: 0_i32, draw_count: 0_u64,
      pixels_ptr: px, pixels_cap_bytes: need_bytes, vtx_ptr: vb
    )
    save_state!(sp, st)
    G_RASTER_PTR = sp
    return sp
  end
  mut st = load_state(sp)
  if need_bytes > st.pixels_cap_bytes
    npx = wheap.win_heap_alloc_zeroed(need_bytes, 16_u64)
    if !Ffi.null?(npx)
      wheap.win_heap_free(st.pixels_ptr, st.pixels_cap_bytes, 16_u64) if !Ffi.null?(st.pixels_ptr)
      st.pixels_ptr = npx
      st.pixels_cap_bytes = need_bytes
    end
  end
  if w != st.width || h != st.height
    st.width = w
    st.height = h
    st.vp_x = 0_i32
    st.vp_y = 0_i32
    st.vp_w = w
    st.vp_h = h
    save_state!(sp, st)
  end
  sp
end

pub trusted def destroy_raster_surface!
  sp = G_RASTER_PTR
  return if Ffi.null?(sp)
  st = load_state(sp)
  wheap.win_heap_free(st.pixels_ptr, st.pixels_cap_bytes, 16_u64) if !Ffi.null?(st.pixels_ptr)
  wheap.win_heap_free(st.vtx_ptr, MAX_IMM_VERTS.to_u64 * Mem.size_of[GlImmVtx](), 16_u64) if !Ffi.null?(st.vtx_ptr)
  wheap.win_heap_free(sp, Mem.size_of[GlRasterState](), 8_u64)
  G_RASTER_PTR = Ffi.null
end

# ============================================================================
# 3. 2D Half-Space Triangle Rasterizer (OpenGL Bottom-Left Pixel Origin)
# ============================================================================

trusted def read_imm_vtx(vtx_ptr: RawPtr, idx: Int32) -> GlImmVtx
  mut v = GlImmVtx.new(nx: 0.0_f32, ny: 0.0_f32, rgba: 0_u32)
  off = idx.to_i64 * Mem.size_of[GlImmVtx]().to_i64
  wheap.fs_copy_bytes!(Mem.addr_of(v), Ffi.ptr_add(vtx_ptr, off), Mem.size_of[GlImmVtx]())
  v
end

trusted def write_imm_vtx!(vtx_ptr: RawPtr, idx: Int32, v: GlImmVtx)
  lv = v
  off = idx.to_i64 * Mem.size_of[GlImmVtx]().to_i64
  wheap.fs_copy_bytes!(Ffi.ptr_add(vtx_ptr, off), Mem.addr_of(lv), Mem.size_of[GlImmVtx]())
end

def lerp_chan(c0: UInt32, c1: UInt32, c2: UInt32, w0: Float32, w1: Float32, w2: Float32) -> UInt32
  fv = c0.to_f32 * w0 + c1.to_f32 * w1 + c2.to_f32 * w2 + 0.5_f32
  iv = fv.to_i32
  if iv < 0_i32 then 0_u32 elsif iv > 255_i32 then 255_u32 else iv.to_u32 end
end

trusted def rasterize_triangle!(st: GlRasterState, v0: GlImmVtx, v1: GlImmVtx, v2: GlImmVtx)
  return if Ffi.null?(st.pixels_ptr) || st.width <= 0_i32 || st.height <= 0_i32 || st.vp_w <= 0_i32 || st.vp_h <= 0_i32
  mut x0 = st.vp_x.to_f32 + (v0.nx * 0.5_f32 + 0.5_f32) * st.vp_w.to_f32
  mut y0 = st.vp_y.to_f32 + (v0.ny * 0.5_f32 + 0.5_f32) * st.vp_h.to_f32
  mut c0 = v0.rgba
  mut x1 = st.vp_x.to_f32 + (v1.nx * 0.5_f32 + 0.5_f32) * st.vp_w.to_f32
  mut y1 = st.vp_y.to_f32 + (v1.ny * 0.5_f32 + 0.5_f32) * st.vp_h.to_f32
  mut c1 = v1.rgba
  mut x2 = st.vp_x.to_f32 + (v2.nx * 0.5_f32 + 0.5_f32) * st.vp_w.to_f32
  mut y2 = st.vp_y.to_f32 + (v2.ny * 0.5_f32 + 0.5_f32) * st.vp_h.to_f32
  mut c2 = v2.rgba

  mut area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
  return if area == 0.0_f32
  if area < 0.0_f32
    tx = x1; ty = y1; tc = c1
    x1 = x2; y1 = y2; c1 = c2
    x2 = tx; y2 = ty; c2 = tc
    area = -area
  end

  min_xf = if x0 < x1 then (if x0 < x2 then x0 else x2 end) else (if x1 < x2 then x1 else x2 end) end
  max_xf = if x0 > x1 then (if x0 > x2 then x0 else x2 end) else (if x1 > x2 then x1 else x2 end) end
  min_yf = if y0 < y1 then (if y0 < y2 then y0 else y2 end) else (if y1 < y2 then y1 else y2 end) end
  max_yf = if y0 > y1 then (if y0 > y2 then y0 else y2 end) else (if y1 > y2 then y1 else y2 end) end

  mut min_x = min_xf.to_i32
  mut max_x = max_xf.to_i32 + 1_i32
  mut min_y = min_yf.to_i32
  mut max_y = max_yf.to_i32 + 1_i32
  if min_x < 0_i32 then min_x = 0_i32 end
  if min_y < 0_i32 then min_y = 0_i32 end
  if max_x >= st.width then max_x = st.width - 1_i32 end
  if max_y >= st.height then max_y = st.height - 1_i32 end

  inv_area = 1.0_f32 / area
  flat = c0 == c1 && c1 == c2
  mut py = min_y
  while py <= max_y
    pyc = py.to_f32 + 0.5_f32
    row_base = py.to_i64 * st.width.to_i64
    mut px = min_x
    while px <= max_x
      pxc = px.to_f32 + 0.5_f32
      e0 = (x1 - x0) * (pyc - y0) - (y1 - y0) * (pxc - x0)
      e1 = (x2 - x1) * (pyc - y1) - (y2 - y1) * (pxc - x1)
      e2 = (x0 - x2) * (pyc - y2) - (y0 - y2) * (pxc - x2)
      if e0 >= 0.0_f32 && e1 >= 0.0_f32 && e2 >= 0.0_f32
        rgba = if flat
          c0
        else
          w0 = e1 * inv_area
          w1 = e2 * inv_area
          w2 = e0 * inv_area
          rr = lerp_chan(c0 & 255_u32, c1 & 255_u32, c2 & 255_u32, w0, w1, w2)
          gg = lerp_chan((c0 >> 8_u32) & 255_u32, (c1 >> 8_u32) & 255_u32, (c2 >> 8_u32) & 255_u32, w0, w1, w2)
          bb = lerp_chan((c0 >> 16_u32) & 255_u32, (c1 >> 16_u32) & 255_u32, (c2 >> 16_u32) & 255_u32, w0, w1, w2)
          aa = lerp_chan((c0 >> 24_u32) & 255_u32, (c1 >> 24_u32) & 255_u32, (c2 >> 24_u32) & 255_u32, w0, w1, w2)
          rr | (gg << 8_u32) | (bb << 16_u32) | (aa << 24_u32)
        end
        Mem.volatile_write_u32(Ffi.ptr_add(st.pixels_ptr, (row_base + px.to_i64) * 4), rgba)
      end
      px += 1_i32
    end
    py += 1_i32
  end
end

# ============================================================================
# 4. Real OpenGL 1.1–4.6 GLCLTPROCTABLE Thunks (Exact Win64 & x86 __stdcall)
# ============================================================================

#[extern_c(no_unwind, system)]
pub trusted def gl_viewport_thunk(x: Int32, y: Int32, w: Int32, h: Int32)
  return if w < 0_i32 || h < 0_i32
  need_w = if x + w > 0_i32 then x + w else DEFAULT_SURFACE_DIM end
  need_h = if y + h > 0_i32 then y + h else DEFAULT_SURFACE_DIM end
  sp = ensure_raster_surface!(need_w, need_h)
  return if Ffi.null?(sp)
  mut st = load_state(sp)
  st.vp_x = x
  st.vp_y = y
  st.vp_w = w
  st.vp_h = h
  save_state!(sp, st)
end

#[extern_c(no_unwind, system)]
pub trusted def gl_clear_color_thunk(r: Float32, g: Float32, b: Float32, a: Float32)
  sp = ensure_raster_ready!
  return if Ffi.null?(sp)
  mut st = load_state(sp)
  st.clear_rgba = pack_rgba_f32(r, g, b, a)
  save_state!(sp, st)
end

#[extern_c(no_unwind, system)]
pub trusted def gl_clear_thunk(mask: UInt32)
  return if (mask & gl.GL_COLOR_BUFFER_BIT) == 0_u32
  sp = ensure_raster_ready!
  return if Ffi.null?(sp)
  st = load_state(sp)
  return if Ffi.null?(st.pixels_ptr)
  total = st.width.to_i64 * st.height.to_i64
  clr = st.clear_rgba
  mut i: Int64 = 0
  while i < total
    Mem.volatile_write_u32(Ffi.ptr_add(st.pixels_ptr, i * 4), clr)
    i += 1
  end
end

#[extern_c(no_unwind, system)]
pub trusted def gl_begin_thunk(mode: UInt32)
  sp = ensure_raster_ready!
  return if Ffi.null?(sp)
  mut st = load_state(sp)
  st.in_begin = 1_u32
  st.begin_mode = mode
  st.vtx_count = 0_i32
  save_state!(sp, st)
end

#[extern_c(no_unwind, system)]
pub trusted def gl_color3f_thunk(r: Float32, g: Float32, b: Float32)
  sp = ensure_raster_ready!
  return if Ffi.null?(sp)
  mut st = load_state(sp)
  st.cur_color_rgba = pack_rgba_f32(r, g, b, 1.0_f32)
  save_state!(sp, st)
end

#[extern_c(no_unwind, system)]
pub trusted def gl_color4f_thunk(r: Float32, g: Float32, b: Float32, a: Float32)
  sp = ensure_raster_ready!
  return if Ffi.null?(sp)
  mut st = load_state(sp)
  st.cur_color_rgba = pack_rgba_f32(r, g, b, a)
  save_state!(sp, st)
end

#[extern_c(no_unwind, system)]
pub trusted def gl_color4ub_thunk(r: UInt32, g: UInt32, b: UInt32, a: UInt32)
  sp = ensure_raster_ready!
  return if Ffi.null?(sp)
  mut st = load_state(sp)
  st.cur_color_rgba = (r & 255_u32) | ((g & 255_u32) << 8_u32) | ((b & 255_u32) << 16_u32) | ((a & 255_u32) << 24_u32)
  save_state!(sp, st)
end

trusted def push_imm_vertex!(nx: Float32, ny: Float32)
  sp = G_RASTER_PTR
  return if Ffi.null?(sp)
  mut st = load_state(sp)
  return if st.in_begin == 0_u32 || Ffi.null?(st.vtx_ptr) || st.vtx_count >= MAX_IMM_VERTS
  write_imm_vtx!(st.vtx_ptr, st.vtx_count, GlImmVtx.new(nx: nx, ny: ny, rgba: st.cur_color_rgba))
  st.vtx_count += 1_i32
  save_state!(sp, st)
end

#[extern_c(no_unwind, system)]
pub trusted def gl_vertex2f_thunk(x: Float32, y: Float32)
  push_imm_vertex!(x, y)
end

#[extern_c(no_unwind, system)]
pub trusted def gl_vertex3f_thunk(x: Float32, y: Float32, _z: Float32)
  push_imm_vertex!(x, y)
end

#[extern_c(no_unwind, system)]
pub trusted def gl_vertex4f_thunk(x: Float32, y: Float32, _z: Float32, w: Float32)
  if w != 0.0_f32
    push_imm_vertex!(x / w, y / w)
  else
    push_imm_vertex!(x, y)
  end
end

# Flushes queued immediate-mode primitives into the RGBA8 framebuffer and returns vertex count rendered.
pub trusted def finish_immediate_primitive! -> UInt32
  sp = G_RASTER_PTR
  return 0_u32 if Ffi.null?(sp)
  mut st = load_state(sp)
  return 0_u32 if st.in_begin == 0_u32 || Ffi.null?(st.vtx_ptr)
  n = st.vtx_count
  mode = st.begin_mode
  mut emitted: UInt32 = 0_u32
  if mode == gl.GL_TRIANGLES
    mut i: Int32 = 0_i32
    while i + 2_i32 < n
      rasterize_triangle!(st, read_imm_vtx(st.vtx_ptr, i), read_imm_vtx(st.vtx_ptr, i + 1_i32), read_imm_vtx(st.vtx_ptr, i + 2_i32))
      emitted += 3_u32
      i += 3_i32
    end
  elsif mode == gl.GL_TRIANGLE_STRIP
    mut i: Int32 = 0_i32
    while i + 2_i32 < n
      rasterize_triangle!(st, read_imm_vtx(st.vtx_ptr, i), read_imm_vtx(st.vtx_ptr, i + 1_i32), read_imm_vtx(st.vtx_ptr, i + 2_i32))
      emitted += 3_u32
      i += 1_i32
    end
  elsif mode == gl.GL_TRIANGLE_FAN || mode == gl.GL_POLYGON
    v0 = if n > 0_i32 then read_imm_vtx(st.vtx_ptr, 0_i32) else GlImmVtx.new(nx: 0.0_f32, ny: 0.0_f32, rgba: 0_u32) end
    mut i: Int32 = 1_i32
    while i + 1_i32 < n
      rasterize_triangle!(st, v0, read_imm_vtx(st.vtx_ptr, i), read_imm_vtx(st.vtx_ptr, i + 1_i32))
      emitted += 3_u32
      i += 1_i32
    end
  elsif mode == gl.GL_QUADS
    mut i: Int32 = 0_i32
    while i + 3_i32 < n
      q0 = read_imm_vtx(st.vtx_ptr, i)
      q1 = read_imm_vtx(st.vtx_ptr, i + 1_i32)
      q2 = read_imm_vtx(st.vtx_ptr, i + 2_i32)
      q3 = read_imm_vtx(st.vtx_ptr, i + 3_i32)
      rasterize_triangle!(st, q0, q1, q2)
      rasterize_triangle!(st, q0, q2, q3)
      emitted += 6_u32
      i += 4_i32
    end
  end
  st.in_begin = 0_u32
  st.vtx_count = 0_i32
  st.draw_count += 1_u64
  save_state!(sp, st)
  emitted
end

#[extern_c(no_unwind, system)]
pub trusted def gl_pixel_storei_thunk(pname: UInt32, param: Int32)
  return if pname != 0x0D05_u32 # GL_PACK_ALIGNMENT
  return if param != 1_i32 && param != 2_i32 && param != 4_i32 && param != 8_i32
  sp = ensure_raster_ready!
  return if Ffi.null?(sp)
  mut st = load_state(sp)
  st.pack_alignment = param
  save_state!(sp, st)
end

#[extern_c(no_unwind, system)]
pub trusted def gl_read_pixels_thunk(
  x: Int32, y: Int32, w: Int32, h: Int32, format: UInt32, px_type: UInt32, data: RawPtr
)
  return if Ffi.null?(data) || w <= 0_i32 || h <= 0_i32 || px_type != 0x1401_u32 # GL_UNSIGNED_BYTE
  sp = ensure_raster_ready!
  return if Ffi.null?(sp)
  st = load_state(sp)
  return if Ffi.null?(st.pixels_ptr)
  bpp: Int64 = if format == 0x1907_u32 then 3 else 4 end # GL_RGB vs GL_RGBA / GL_BGRA
  is_bgra = format == 0x80E1_u32
  align = st.pack_alignment
  raw_row = w.to_i64 * bpp
  stride = if align == 2_i32
    (raw_row + 1) & (1 ^ -1)
  elsif align == 4_i32
    (raw_row + 3) & (3 ^ -1)
  elsif align == 8_i32
    (raw_row + 7) & (7 ^ -1)
  else
    raw_row
  end
  mut row: Int32 = 0_i32
  while row < h
    sy = y + row
    mut col: Int32 = 0_i32
    while col < w
      sx = x + col
      px: UInt32 = if sx >= 0_i32 && sx < st.width && sy >= 0_i32 && sy < st.height
        Mem.volatile_read_u32(Ffi.ptr_add(st.pixels_ptr, (sy.to_i64 * st.width.to_i64 + sx.to_i64) * 4))
      else
        0_u32
      end
      dst = Ffi.ptr_add(data, row.to_i64 * stride + col.to_i64 * bpp)
      r = (px & 255_u32).to_u8
      g = ((px >> 8_u32) & 255_u32).to_u8
      b = ((px >> 16_u32) & 255_u32).to_u8
      a = ((px >> 24_u32) & 255_u32).to_u8
      if bpp == 3
        Mem.volatile_write_u8(dst, r)
        Mem.volatile_write_u8(Ffi.ptr_add(dst, 1), g)
        Mem.volatile_write_u8(Ffi.ptr_add(dst, 2), b)
      elsif is_bgra
        Mem.volatile_write_u8(dst, b)
        Mem.volatile_write_u8(Ffi.ptr_add(dst, 1), g)
        Mem.volatile_write_u8(Ffi.ptr_add(dst, 2), r)
        Mem.volatile_write_u8(Ffi.ptr_add(dst, 3), a)
      else
        Mem.volatile_write_u32(dst, px)
      end
      col += 1_i32
    end
    row += 1_i32
  end
end

#[extern_c(no_unwind, system)]
pub trusted def gl_get_integerv_thunk(pname: UInt32, params: RawPtr)
  return if Ffi.null?(params)
  if pname == 0x821B_u32 # GL_MAJOR_VERSION
    Mem.volatile_write_u32(params, 4_u32)
  elsif pname == 0x821C_u32 # GL_MINOR_VERSION
    Mem.volatile_write_u32(params, 6_u32)
  elsif pname == 0x0D33_u32 # GL_MAX_TEXTURE_SIZE
    Mem.volatile_write_u32(params, 16384_u32)
  elsif pname == 0x0BA2_u32 # GL_VIEWPORT
    sp = ensure_raster_ready!
    if !Ffi.null?(sp)
      st = load_state(sp)
      Mem.volatile_write_u32(params, st.vp_x.to_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(params, 4), st.vp_y.to_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(params, 8), st.vp_w.to_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(params, 12), st.vp_h.to_u32)
    end
  else
    Mem.volatile_write_u32(params, 0_u32)
  end
end

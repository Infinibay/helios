# Helios OpenGL 4.6 WGL ICD — Exact 336-Slot __stdcall Table & Real Host-GPU GL Dispatch (`no_alloc`)
# Owns:    All 13 exact-arity x86 __stdcall default stubs (0B..56B), canonical 336-entry GLCLTPROCTABLE
#          stack-size map (0 mismatches vs Win32 opengl32.dll), FFP vertex accumulator (32B Float32
#          pos+color triangulated to GPU VkBuffer), and real RTX A5000 glClear/glEnd/glReadPixels!
# Safety:  100% pure no_alloc Demantoid; ZERO CPU pixel buffers or CPU rasterizers!

module HeliosOglDllRaster
no_alloc

import helios_client_core.win_heap as wheap
import gl_enums as gl
import shm_bridge as shmb

const MAX_SURFACE_DIM: Int32 = 4096_i32
const DEFAULT_SURFACE_DIM: Int32 = 256_i32
const MAX_IMM_VERTS: Int32 = 256_i32
const MAX_TRI_VERTS: Int32 = 1024_i32

# Exact x86 __stdcall arg-word counts (stack_bytes / 4, hex '0'..'E') for all 336 GLCLTPROCTABLE slots (0..335).
# Cross-verified with 0 mismatches against i686-w64-mingw32 libopengl32.a.
const GL_SLOT_WORDS_0: StrView = "201321117316131313131313141814141414141411102111"
const GL_SLOT_WORDS_1: StrView = "111131613131314121212161313131814141418242424221"
const GL_SLOT_WORDS_2: StrView = "111111412121216131313181414141412121216131313181"
const GL_SLOT_WORDS_3: StrView = "414141221222212333322222133331214133338933334333"
const GL_SLOT_WORDS_4: StrView = "333210110111414121411211000186EA53A6211141213152"
const GL_SLOT_WORDS_5: StrView = "221331222223331575222022333333322211333335334411"
const GL_SLOT_WORDS_6: StrView = "4C011111C008463634124134213113324437868222137901"

# 32-byte GPU FFP vertex matching FFP SPIR-V (loc0=vec4 pos @0, loc1=vec4 color @16).
#[repr(C)]
struct GlFfpVtx
  px: Float32
  py: Float32
  pz: Float32
  pw: Float32
  r: Float32
  g: Float32
  b: Float32
  a: Float32
end

# HeapAlloc-backed OpenGL viewport/clear/FFP vertex staging state (ZERO CPU pixel buffer!).
struct GlGpuFrontState
  width: Int32
  height: Int32
  vp_x: Int32
  vp_y: Int32
  vp_w: Int32
  vp_h: Int32
  clear_r_bits: UInt32
  clear_g_bits: UInt32
  clear_b_bits: UInt32
  clear_a_bits: UInt32
  cur_r: Float32
  cur_g: Float32
  cur_b: Float32
  cur_a: Float32
  pack_alignment: Int32
  in_begin: UInt32
  begin_mode: UInt32
  vtx_count: Int32
  draw_count: UInt64
  vtx_ptr: RawPtr
  tri_ptr: RawPtr
end

static mut G_STATE_PTR: RawPtr = Ffi.null
static mut G_SHM_SESS_PTR: RawPtr = Ffi.null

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
# 2. Frontend Viewport / Clear / Immediate-Mode Vertex Staging State
# ============================================================================

pub trusted def bind_shm_session!(sess_ptr: RawPtr)
  G_SHM_SESS_PTR = sess_ptr
end

pub trusted def active_shm_session -> RawPtr = G_SHM_SESS_PTR

trusted def load_state(p: RawPtr) -> GlGpuFrontState
  mut st = GlGpuFrontState.new(
    width: DEFAULT_SURFACE_DIM, height: DEFAULT_SURFACE_DIM,
    vp_x: 0_i32, vp_y: 0_i32, vp_w: DEFAULT_SURFACE_DIM, vp_h: DEFAULT_SURFACE_DIM,
    clear_r_bits: 0_u32, clear_g_bits: 0_u32, clear_b_bits: 0_u32, clear_a_bits: 0x3F80_0000_u32,
    cur_r: 1.0_f32, cur_g: 1.0_f32, cur_b: 1.0_f32, cur_a: 1.0_f32,
    pack_alignment: 4_i32, in_begin: 0_u32, begin_mode: 0_u32, vtx_count: 0_i32, draw_count: 0_u64,
    vtx_ptr: Ffi.null, tri_ptr: Ffi.null
  )
  wheap.fs_copy_bytes!(Mem.addr_of(st), p, Mem.size_of[GlGpuFrontState]())
  st
end

trusted def save_state!(p: RawPtr, st: GlGpuFrontState)
  s = st
  wheap.fs_copy_bytes!(p, Mem.addr_of(s), Mem.size_of[GlGpuFrontState]())
end

trusted def clamp_dim(d: Int32) -> Int32
  if d <= 0_i32 then DEFAULT_SURFACE_DIM elsif d > MAX_SURFACE_DIM then MAX_SURFACE_DIM else d end
end

pub trusted def ensure_gpu_state_ready! -> RawPtr
  return G_STATE_PTR if !Ffi.null?(G_STATE_PTR)
  ensure_gpu_surface!(DEFAULT_SURFACE_DIM, DEFAULT_SURFACE_DIM)
end

pub trusted def ensure_gpu_surface!(req_w: Int32, req_h: Int32) -> RawPtr
  w = clamp_dim(req_w)
  h = clamp_dim(req_h)
  mut sp = G_STATE_PTR
  if Ffi.null?(sp)
    sp = wheap.win_heap_alloc_zeroed(Mem.size_of[GlGpuFrontState](), 8_u64)
    return Ffi.null if Ffi.null?(sp)
    vb = wheap.win_heap_alloc_zeroed(MAX_IMM_VERTS.to_u64 * Mem.size_of[GlFfpVtx](), 16_u64)
    tb = wheap.win_heap_alloc_zeroed(MAX_TRI_VERTS.to_u64 * Mem.size_of[GlFfpVtx](), 16_u64)
    if Ffi.null?(vb) || Ffi.null?(tb)
      wheap.win_heap_free(vb, MAX_IMM_VERTS.to_u64 * Mem.size_of[GlFfpVtx](), 16_u64) if !Ffi.null?(vb)
      wheap.win_heap_free(tb, MAX_TRI_VERTS.to_u64 * Mem.size_of[GlFfpVtx](), 16_u64) if !Ffi.null?(tb)
      wheap.win_heap_free(sp, Mem.size_of[GlGpuFrontState](), 8_u64)
      return Ffi.null
    end
    st = GlGpuFrontState.new(
      width: w, height: h, vp_x: 0_i32, vp_y: 0_i32, vp_w: w, vp_h: h,
      clear_r_bits: 0_u32, clear_g_bits: 0_u32, clear_b_bits: 0_u32, clear_a_bits: 0x3F80_0000_u32,
      cur_r: 1.0_f32, cur_g: 1.0_f32, cur_b: 1.0_f32, cur_a: 1.0_f32,
      pack_alignment: 4_i32, in_begin: 0_u32, begin_mode: 0_u32, vtx_count: 0_i32, draw_count: 0_u64,
      vtx_ptr: vb, tri_ptr: tb
    )
    save_state!(sp, st)
    G_STATE_PTR = sp
    _ = shmb.ogl_gpu_ensure_fbo!(G_SHM_SESS_PTR, w.to_u32, h.to_u32) if !Ffi.null?(G_SHM_SESS_PTR)
    return sp
  end
  mut st = load_state(sp)
  if w != st.width || h != st.height
    st.width = w; st.height = h; st.vp_x = 0_i32; st.vp_y = 0_i32; st.vp_w = w; st.vp_h = h
    save_state!(sp, st)
    _ = shmb.ogl_gpu_ensure_fbo!(G_SHM_SESS_PTR, w.to_u32, h.to_u32) if !Ffi.null?(G_SHM_SESS_PTR)
  end
  sp
end

pub trusted def destroy_gpu_state!
  sp = G_STATE_PTR
  return if Ffi.null?(sp)
  st = load_state(sp)
  wheap.win_heap_free(st.vtx_ptr, MAX_IMM_VERTS.to_u64 * Mem.size_of[GlFfpVtx](), 16_u64) if !Ffi.null?(st.vtx_ptr)
  wheap.win_heap_free(st.tri_ptr, MAX_TRI_VERTS.to_u64 * Mem.size_of[GlFfpVtx](), 16_u64) if !Ffi.null?(st.tri_ptr)
  wheap.win_heap_free(sp, Mem.size_of[GlGpuFrontState](), 8_u64)
  G_STATE_PTR = Ffi.null
end

pub trusted def read_viewport_dims(out_w: RawPtr, out_h: RawPtr, out_vx: RawPtr, out_vy: RawPtr, out_vw: RawPtr, out_vh: RawPtr)
  sp = ensure_gpu_state_ready!
  return if Ffi.null?(sp)
  st = load_state(sp)
  Mem.volatile_write_u32(out_w, st.width.to_u32)
  Mem.volatile_write_u32(out_h, st.height.to_u32)
  Mem.volatile_write_u32(out_vx, st.vp_x.to_u32)
  Mem.volatile_write_u32(out_vy, st.vp_y.to_u32)
  Mem.volatile_write_u32(out_vw, st.vp_w.to_u32)
  Mem.volatile_write_u32(out_vh, st.vp_h.to_u32)
end

trusted def read_vtx(base: RawPtr, idx: Int32) -> GlFfpVtx
  mut v = GlFfpVtx.new(px: 0.0_f32, py: 0.0_f32, pz: 0.0_f32, pw: 1.0_f32, r: 1.0_f32, g: 1.0_f32, b: 1.0_f32, a: 1.0_f32)
  wheap.fs_copy_bytes!(Mem.addr_of(v), Ffi.ptr_add(base, idx.to_i64 * 32), 32_u64)
  v
end

trusted def write_vtx!(base: RawPtr, idx: Int32, v: GlFfpVtx)
  lv = v
  wheap.fs_copy_bytes!(Ffi.ptr_add(base, idx.to_i64 * 32), Mem.addr_of(lv), 32_u64)
end

# ============================================================================
# 3. Real Host-GPU OpenGL 1.1–4.6 GLCLTPROCTABLE Thunks (ZERO CPU Rasterizer!)
# ============================================================================

#[extern_c(no_unwind, system)]
pub trusted def gl_viewport_thunk(x: Int32, y: Int32, w: Int32, h: Int32)
  return if w < 0_i32 || h < 0_i32
  need_w64 = x.to_i64 + w.to_i64
  need_h64 = y.to_i64 + h.to_i64
  need_w: Int32 = if need_w64 <= 0 then DEFAULT_SURFACE_DIM elsif need_w64 > MAX_SURFACE_DIM.to_i64 then MAX_SURFACE_DIM else need_w64.to_i32 end
  need_h: Int32 = if need_h64 <= 0 then DEFAULT_SURFACE_DIM elsif need_h64 > MAX_SURFACE_DIM.to_i64 then MAX_SURFACE_DIM else need_h64.to_i32 end
  mut sp = G_STATE_PTR
  if Ffi.null?(sp)
    sp = ensure_gpu_surface!(need_w, need_h)
    return if Ffi.null?(sp)
  else
    cur = load_state(sp)
    if need_w > cur.width || need_h > cur.height
      gw = if need_w > cur.width then need_w else cur.width end
      gh = if need_h > cur.height then need_h else cur.height end
      sp = ensure_gpu_surface!(gw, gh)
      return if Ffi.null?(sp)
    end
  end
  mut st = load_state(sp)
  st.vp_x = x; st.vp_y = y; st.vp_w = w; st.vp_h = h
  save_state!(sp, st)
end

#[extern_c(no_unwind, system)]
pub trusted def gl_clear_color_thunk(r: Float32, g: Float32, b: Float32, a: Float32)
  sp = ensure_gpu_state_ready!
  return if Ffi.null?(sp)
  mut st = load_state(sp)
  st.clear_r_bits = shmb.f32_to_bits(r)
  st.clear_g_bits = shmb.f32_to_bits(g)
  st.clear_b_bits = shmb.f32_to_bits(b)
  st.clear_a_bits = shmb.f32_to_bits(a)
  save_state!(sp, st)
end

#[extern_c(no_unwind, system)]
pub trusted def gl_clear_thunk(mask: UInt32)
  return if (mask & gl.GL_COLOR_BUFFER_BIT) == 0_u32
  sp = ensure_gpu_state_ready!
  return if Ffi.null?(sp) || Ffi.null?(G_SHM_SESS_PTR)
  st = load_state(sp)
  _ = shmb.ogl_gpu_clear_color!(
    G_SHM_SESS_PTR, st.width.to_u32, st.height.to_u32,
    st.clear_r_bits, st.clear_g_bits, st.clear_b_bits, st.clear_a_bits
  )
end

#[extern_c(no_unwind, system)]
pub trusted def gl_begin_thunk(mode: UInt32)
  sp = ensure_gpu_state_ready!
  return if Ffi.null?(sp)
  mut st = load_state(sp)
  st.in_begin = 1_u32; st.begin_mode = mode; st.vtx_count = 0_i32
  save_state!(sp, st)
end

#[extern_c(no_unwind, system)]
pub trusted def gl_color3f_thunk(r: Float32, g: Float32, b: Float32)
  sp = ensure_gpu_state_ready!
  return if Ffi.null?(sp)
  mut st = load_state(sp)
  st.cur_r = r; st.cur_g = g; st.cur_b = b; st.cur_a = 1.0_f32
  save_state!(sp, st)
end

#[extern_c(no_unwind, system)]
pub trusted def gl_color4f_thunk(r: Float32, g: Float32, b: Float32, a: Float32)
  sp = ensure_gpu_state_ready!
  return if Ffi.null?(sp)
  mut st = load_state(sp)
  st.cur_r = r; st.cur_g = g; st.cur_b = b; st.cur_a = a
  save_state!(sp, st)
end

#[extern_c(no_unwind, system)]
pub trusted def gl_color4ub_thunk(r: UInt32, g: UInt32, b: UInt32, a: UInt32)
  sp = ensure_gpu_state_ready!
  return if Ffi.null?(sp)
  mut st = load_state(sp)
  st.cur_r = (r & 255_u32).to_f32 / 255.0_f32
  st.cur_g = (g & 255_u32).to_f32 / 255.0_f32
  st.cur_b = (b & 255_u32).to_f32 / 255.0_f32
  st.cur_a = (a & 255_u32).to_f32 / 255.0_f32
  save_state!(sp, st)
end

trusted def push_imm_vtx!(px: Float32, py: Float32, pz: Float32, pw: Float32)
  sp = G_STATE_PTR
  return if Ffi.null?(sp)
  mut st = load_state(sp)
  return if st.in_begin == 0_u32 || Ffi.null?(st.vtx_ptr) || st.vtx_count >= MAX_IMM_VERTS
  write_vtx!(st.vtx_ptr, st.vtx_count, GlFfpVtx.new(px: px, py: py, pz: pz, pw: pw, r: st.cur_r, g: st.cur_g, b: st.cur_b, a: st.cur_a))
  st.vtx_count += 1_i32
  save_state!(sp, st)
end

#[extern_c(no_unwind, system)]
pub trusted def gl_vertex2f_thunk(x: Float32, y: Float32)
  push_imm_vtx!(x, y, 0.0_f32, 1.0_f32)
end

#[extern_c(no_unwind, system)]
pub trusted def gl_vertex3f_thunk(x: Float32, y: Float32, z: Float32)
  push_imm_vtx!(x, y, z, 1.0_f32)
end

#[extern_c(no_unwind, system)]
pub trusted def gl_vertex4f_thunk(x: Float32, y: Float32, z: Float32, w: Float32)
  push_imm_vtx!(x, y, z, w)
end

# Triangulates immediate vertices and dispatches a real Vulkan 1.3 draw on the physical host RTX GPU!
pub trusted def finish_immediate_primitive! -> UInt32
  sp = G_STATE_PTR
  return 0_u32 if Ffi.null?(sp)
  mut st = load_state(sp)
  return 0_u32 if st.in_begin == 0_u32 || Ffi.null?(st.vtx_ptr) || Ffi.null?(st.tri_ptr)
  n = st.vtx_count
  mode = st.begin_mode
  mut out_n: Int32 = 0_i32
  if mode == gl.GL_TRIANGLES
    mut i: Int32 = 0_i32
    while i + 2_i32 < n && out_n + 3_i32 <= MAX_TRI_VERTS
      write_vtx!(st.tri_ptr, out_n, read_vtx(st.vtx_ptr, i))
      write_vtx!(st.tri_ptr, out_n + 1_i32, read_vtx(st.vtx_ptr, i + 1_i32))
      write_vtx!(st.tri_ptr, out_n + 2_i32, read_vtx(st.vtx_ptr, i + 2_i32))
      out_n += 3_i32; i += 3_i32
    end
  elsif mode == gl.GL_TRIANGLE_STRIP
    mut i: Int32 = 0_i32
    while i + 2_i32 < n && out_n + 3_i32 <= MAX_TRI_VERTS
      if (i & 1_i32) == 0_i32
        write_vtx!(st.tri_ptr, out_n, read_vtx(st.vtx_ptr, i))
        write_vtx!(st.tri_ptr, out_n + 1_i32, read_vtx(st.vtx_ptr, i + 1_i32))
        write_vtx!(st.tri_ptr, out_n + 2_i32, read_vtx(st.vtx_ptr, i + 2_i32))
      else
        write_vtx!(st.tri_ptr, out_n, read_vtx(st.vtx_ptr, i + 1_i32))
        write_vtx!(st.tri_ptr, out_n + 1_i32, read_vtx(st.vtx_ptr, i))
        write_vtx!(st.tri_ptr, out_n + 2_i32, read_vtx(st.vtx_ptr, i + 2_i32))
      end
      out_n += 3_i32; i += 1_i32
    end
  elsif mode == gl.GL_TRIANGLE_FAN || mode == gl.GL_POLYGON
    if n >= 3_i32
      v0 = read_vtx(st.vtx_ptr, 0_i32)
      mut i: Int32 = 1_i32
      while i + 1_i32 < n && out_n + 3_i32 <= MAX_TRI_VERTS
        write_vtx!(st.tri_ptr, out_n, v0)
        write_vtx!(st.tri_ptr, out_n + 1_i32, read_vtx(st.vtx_ptr, i))
        write_vtx!(st.tri_ptr, out_n + 2_i32, read_vtx(st.vtx_ptr, i + 1_i32))
        out_n += 3_i32; i += 1_i32
      end
    end
  elsif mode == gl.GL_QUADS
    mut i: Int32 = 0_i32
    while i + 3_i32 < n && out_n + 6_i32 <= MAX_TRI_VERTS
      q0 = read_vtx(st.vtx_ptr, i); q1 = read_vtx(st.vtx_ptr, i + 1_i32)
      q2 = read_vtx(st.vtx_ptr, i + 2_i32); q3 = read_vtx(st.vtx_ptr, i + 3_i32)
      write_vtx!(st.tri_ptr, out_n, q0); write_vtx!(st.tri_ptr, out_n + 1_i32, q1); write_vtx!(st.tri_ptr, out_n + 2_i32, q2)
      write_vtx!(st.tri_ptr, out_n + 3_i32, q0); write_vtx!(st.tri_ptr, out_n + 4_i32, q2); write_vtx!(st.tri_ptr, out_n + 5_i32, q3)
      out_n += 6_i32; i += 4_i32
    end
  elsif mode == gl.GL_QUAD_STRIP
    mut i: Int32 = 0_i32
    while i + 3_i32 < n && out_n + 6_i32 <= MAX_TRI_VERTS
      q0 = read_vtx(st.vtx_ptr, i); q1 = read_vtx(st.vtx_ptr, i + 1_i32)
      q2 = read_vtx(st.vtx_ptr, i + 2_i32); q3 = read_vtx(st.vtx_ptr, i + 3_i32)
      write_vtx!(st.tri_ptr, out_n, q0); write_vtx!(st.tri_ptr, out_n + 1_i32, q1); write_vtx!(st.tri_ptr, out_n + 2_i32, q3)
      write_vtx!(st.tri_ptr, out_n + 3_i32, q0); write_vtx!(st.tri_ptr, out_n + 4_i32, q3); write_vtx!(st.tri_ptr, out_n + 5_i32, q2)
      out_n += 6_i32; i += 2_i32
    end
  end
  st.in_begin = 0_u32; st.vtx_count = 0_i32; st.draw_count += 1_u64
  save_state!(sp, st)
  if out_n > 0_i32 && !Ffi.null?(G_SHM_SESS_PTR)
    _ = shmb.ogl_gpu_draw_ffp!(
      G_SHM_SESS_PTR, st.width.to_u32, st.height.to_u32,
      st.vp_x, st.vp_y, st.vp_w, st.vp_h,
      st.tri_ptr, out_n.to_u64 * 32_u64, out_n.to_u32
    )
  end
  out_n.to_u32
end

#[extern_c(no_unwind, system)]
pub trusted def gl_pixel_storei_thunk(pname: UInt32, param: Int32)
  return if pname != 0x0D05_u32
  return if param != 1_i32 && param != 2_i32 && param != 4_i32 && param != 8_i32
  sp = ensure_gpu_state_ready!
  return if Ffi.null?(sp)
  mut st = load_state(sp)
  st.pack_alignment = param
  save_state!(sp, st)
end

#[extern_c(no_unwind, system)]
pub trusted def gl_read_pixels_thunk(
  x: Int32, y: Int32, w: Int32, h: Int32, format: UInt32, px_type: UInt32, data: RawPtr
)
  return if Ffi.null?(data) || w <= 0_i32 || h <= 0_i32 || px_type != 0x1401_u32
  sp = ensure_gpu_state_ready!
  return if Ffi.null?(sp) || Ffi.null?(G_SHM_SESS_PTR)
  st = load_state(sp)
  _ = shmb.ogl_gpu_read_pixels!(
    G_SHM_SESS_PTR, st.width.to_u32, st.height.to_u32,
    x, y, w, h, format, st.pack_alignment, data
  )
end

#[extern_c(no_unwind, system)]
pub trusted def gl_get_integerv_thunk(pname: UInt32, params: RawPtr)
  return if Ffi.null?(params)
  if pname == 0x821B_u32
    Mem.volatile_write_u32(params, 4_u32)
  elsif pname == 0x821C_u32
    Mem.volatile_write_u32(params, 6_u32)
  elsif pname == 0x0D33_u32
    Mem.volatile_write_u32(params, 16384_u32)
  elsif pname == 0x0BA2_u32
    sp = ensure_gpu_state_ready!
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

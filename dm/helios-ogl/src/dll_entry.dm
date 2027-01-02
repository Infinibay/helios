# Helios OpenGL 4.6 WGL ICD — Freestanding Windows x64/x86 DLL Entrypoints (`helios_ogl*.dll`)
# Owns:    Loader-lock-safe DllMain + Win32 TLS slot + all 20 mandatory Drv* WGL ICD callbacks +
#          exact 336-entry GLCLTPROCTABLE dispatch table.
# Safety:  Freestanding zero-CRT; imports strictly kernel32.dll, ntdll.dll, gdi32.dll, user32.dll ONLY!
#          All static mut aggregate accesses go through Mem.volatile_read/write_* on Mem.addr_of(...)!

module HeliosOglDll
freestanding

import ogl_abi as oabi
import gl_enums as gl
import wgl_pfd as wgl
import dll_wgl_ext as ext
import dll_gl_raster as rast
import dll_gl_glsl as glsl
import shm_bridge as shmb

#[panic_handler]
def ogl_dll_panic(msg: StrView, file: StrView, line: Int32) -> Never
  _ = (msg, file, line)
  while true
  end
end

# ============================================================================
# 1. Strict Win32 Imports (kernel32 + gdi32 + user32 ONLY — zero CRT / vulkan-1)
# ============================================================================

extern_spec("kernel32", cc: :system)
  def disable_thread_library_calls(hmod: RawPtr) -> Int32 as "DisableThreadLibraryCalls"
  def tls_alloc -> UInt32 as "TlsAlloc"
  def tls_free(idx: UInt32) -> Int32 as "TlsFree"
  def tls_get_value(idx: UInt32) -> RawPtr as "TlsGetValue"
  def tls_set_value(idx: UInt32, val: RawPtr) -> Int32 as "TlsSetValue"
  def get_module_handle_a(name: RawPtr) -> RawPtr as "GetModuleHandleA"
  def get_proc_address(hmod: RawPtr, proc: RawPtr) -> RawPtr as "GetProcAddress"
end

extern_spec("gdi32", cc: :system)
  def gdi_flush -> Int32 as "GdiFlush"
end

extern_spec("user32", cc: :system)
  def window_from_dc(hdc: RawPtr) -> RawPtr as "WindowFromDC"
  def get_client_rect(hwnd: RawPtr, rect_out: RawPtr) -> Int32 as "GetClientRect"
end

# ============================================================================
# 2. Compact Freestanding Process State & 336-Entry GLCLTPROCTABLE (.bss)
# ============================================================================

const DLL_PROCESS_DETACH: UInt32 = 0_u32
const DLL_PROCESS_ATTACH: UInt32 = 1_u32
const TLS_OUT_OF_INDEXES: UInt32 = 0xFFFFFFFF_u32

static mut G_TLS_CTX_SLOT: UInt32 = 0xFFFFFFFF_u32
static mut G_PROC_TABLE_READY: UInt32 = 0_u32
static mut G_PROC_TABLE: oabi.GlCltProcTable = oabi.GlCltProcTable.new(
  c_entries: 336_u32,
  gl_dispatch_table: oabi.GlDispatchTable.new(entries: FixedArray.filled(Ffi.null))
)

static mut G_ACTIVE_CTX_COUNT: UInt32 = 0_u32
static mut G_CURRENT_PF: Int32 = 1_i32
static mut G_CALLBACK_PROCS: Int32 = 0_i32
static mut G_GL_LAST_ERROR: UInt32 = 0_u32
static mut G_PRESENT_SEQ: UInt64 = 0_u64
static mut G_SHM_SESSION_PTR: RawPtr = Ffi.null
static mut G_GDI32_NAME: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
static mut G_KMT_OPEN_NAME: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
static mut G_KMT_ENUM2_NAME: FixedArray[UInt8, 24] = FixedArray.filled(0_u8)
static mut G_KMT_CLOSE_NAME: FixedArray[UInt8, 24] = FixedArray.filled(0_u8)
static mut G_KMT_ESC_NAME: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
static mut G_KMT_PRES_NAME: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)

# Context flags: bit0=alive, bit1=current, bit2=delete_pending (accessed strictly via Mem.volatile_*)
static mut G_CTX_FLAGS: FixedArray[UInt32, 64] = FixedArray.filled(0_u32)
static mut G_CTX_SHARE_GROUP: FixedArray[UInt32, 64] = FixedArray.filled(0_u32)
static mut G_CTX_VIEWPORT_W: FixedArray[Int32, 64] = FixedArray.filled(1280_i32)
static mut G_CTX_VIEWPORT_H: FixedArray[Int32, 64] = FixedArray.filled(720_i32)
static mut G_STRINGS_READY: UInt32 = 0_u32

# Width-safe raw pointer store into memory (4B on i686, 8B on x86_64)
def write_raw_ptr_at(dst: RawPtr, val: RawPtr)
  v = val
  if Mem.size_of[RawPtr]() == 4_u64
    trusted(reason: "store 32-bit RawPtr into x86 dispatch slot") do
      Mem.volatile_write_u32(dst, Mem.volatile_read_u32(Mem.addr_of(v)))
    end
  else
    trusted(reason: "store 64-bit RawPtr into x64 dispatch slot") do
      Mem.volatile_write_u64(dst, Mem.volatile_read_u64(Mem.addr_of(v)))
    end
  end
end

def ctx_flags_read(idx: Int64) -> UInt32
  trusted(reason: "volatile read G_CTX_FLAGS") do Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_CTX_FLAGS), idx * 4)) end
end
def ctx_flags_write(idx: Int64, val: UInt32)
  trusted(reason: "volatile write G_CTX_FLAGS") do Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_CTX_FLAGS), idx * 4), val) end
end
def ctx_share_read(idx: Int64) -> UInt32
  trusted(reason: "volatile read G_CTX_SHARE_GROUP") do Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_CTX_SHARE_GROUP), idx * 4)) end
end
def ctx_share_write(idx: Int64, val: UInt32)
  trusted(reason: "volatile write G_CTX_SHARE_GROUP") do Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_CTX_SHARE_GROUP), idx * 4), val) end
end
def ctx_vp_w_read(idx: Int64) -> Int32
  trusted(reason: "volatile read G_CTX_VIEWPORT_W") do Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_CTX_VIEWPORT_W), idx * 4)).to_i32 end
end
def ctx_vp_w_write(idx: Int64, val: Int32)
  trusted(reason: "volatile write G_CTX_VIEWPORT_W") do Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_CTX_VIEWPORT_W), idx * 4), val.to_u32) end
end
def ctx_vp_h_read(idx: Int64) -> Int32
  trusted(reason: "volatile read G_CTX_VIEWPORT_H") do Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_CTX_VIEWPORT_H), idx * 4)).to_i32 end
end
def ctx_vp_h_write(idx: Int64, val: Int32)
  trusted(reason: "volatile write G_CTX_VIEWPORT_H") do Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_CTX_VIEWPORT_H), idx * 4), val.to_u32) end
end

def ensure_gl_cstrings!
  trusted(reason: "initialize static ASCII D3DKMT lookup string tables once") do
    return if Mem.volatile_read_u32(Mem.addr_of(G_STRINGS_READY)) != 0_u32
    ext.copy_sv_cstr(Mem.addr_of(G_GDI32_NAME), 16, "gdi32.dll")
    ext.copy_sv_cstr(Mem.addr_of(G_KMT_OPEN_NAME), 32, "D3DKMTOpenAdapterFromHdc")
    ext.copy_sv_cstr(Mem.addr_of(G_KMT_ENUM2_NAME), 24, "D3DKMTEnumAdapters2")
    ext.copy_sv_cstr(Mem.addr_of(G_KMT_CLOSE_NAME), 24, "D3DKMTCloseAdapter")
    ext.copy_sv_cstr(Mem.addr_of(G_KMT_ESC_NAME), 16, "D3DKMTEscape")
    ext.copy_sv_cstr(Mem.addr_of(G_KMT_PRES_NAME), 16, "D3DKMTPresent")
    Mem.volatile_write_u32(Mem.addr_of(G_STRINGS_READY), 1_u32)
  end
end

def ensure_shm_session!(hdc: RawPtr)
  ensure_gl_cstrings!
  trusted(reason: "lazily attach live helios-client-core SHM session via gdi32!D3DKMTEscape") do
    return if !Ffi.null?(G_SHM_SESSION_PTR)
    h_gdi = kernel32.get_module_handle_a(Mem.addr_of(G_GDI32_NAME))
    return if Ffi.null?(h_gdi)
    p_open = kernel32.get_proc_address(h_gdi, Mem.addr_of(G_KMT_OPEN_NAME))
    p_enum2 = kernel32.get_proc_address(h_gdi, Mem.addr_of(G_KMT_ENUM2_NAME))
    p_close = kernel32.get_proc_address(h_gdi, Mem.addr_of(G_KMT_CLOSE_NAME))
    p_esc = kernel32.get_proc_address(h_gdi, Mem.addr_of(G_KMT_ESC_NAME))
    p_pres = kernel32.get_proc_address(h_gdi, Mem.addr_of(G_KMT_PRES_NAME))
    return if Ffi.null?(p_esc)
    G_SHM_SESSION_PTR = shmb.attach_ogl_shm_session!(hdc, p_open, p_enum2, p_close, p_esc, p_pres)
    rast.bind_shm_session!(G_SHM_SESSION_PTR)
  end
end

def rawptr_to_u32_id(p: RawPtr) -> UInt32
  return 0_u32 if Ffi.null?(p)
  v = p
  trusted(reason: "read low 32-bit context handle slot index") do
    Mem.volatile_read_u32(Mem.addr_of(v))
  end
end

def id_to_handle(id: UInt32) -> RawPtr
  if id == 0_u32 then Ffi.null else Ffi.ptr_add(Ffi.null, id.to_i64) end
end

# ============================================================================
# 3. OpenGL 1.1-4.6 Core Dispatch Thunks (GLCLTPROCTABLE 336 Slots)
# ============================================================================

#[extern_c(no_unwind, system)]
def gl_get_error_thunk -> UInt32
  trusted(reason: "read and clear GL error latch") do
    e = Mem.volatile_read_u32(Mem.addr_of(G_GL_LAST_ERROR))
    Mem.volatile_write_u32(Mem.addr_of(G_GL_LAST_ERROR), gl.GL_NO_ERROR)
    e
  end
end

#[extern_c(no_unwind, system)]
def gl_viewport_thunk(x: Int32, y: Int32, w: Int32, h: Int32)
  if w < 0_i32 || h < 0_i32
    trusted(reason: "latch GL_INVALID_VALUE") do
      Mem.volatile_write_u32(Mem.addr_of(G_GL_LAST_ERROR), gl.GL_INVALID_VALUE)
    end
    return
  end
  trusted(reason: "update current TLS context viewport and raster surface") do
    rast.gl_viewport_thunk(x, y, w, h)
    slot = Mem.volatile_read_u32(Mem.addr_of(G_TLS_CTX_SLOT))
    if slot != TLS_OUT_OF_INDEXES
      cid = rawptr_to_u32_id(kernel32.tls_get_value(slot))
      if cid >= 1_u32 && cid <= 64_u32
        ctx_vp_w_write((cid - 1_u32).to_i64, w)
        ctx_vp_h_write((cid - 1_u32).to_i64, h)
      end
    end
  end
end

#[extern_c(no_unwind, system)]
def gl_end_thunk
  trusted(reason: "triangulate queued FFP vertices and dispatch real GPU draw on host RTX Vulkan 1.3") do
    _ = rast.finish_immediate_primitive!
  end
end

#[extern_c(no_unwind, system)]
def gl_flush_finish_thunk
  trusted(reason: "flush and wait real host RTX GPU HCMD stream and GDI") do
    _ = shmb.ogl_gpu_flush_and_wait!(G_SHM_SESSION_PTR) if !Ffi.null?(G_SHM_SESSION_PTR)
    _ = gdi32.gdi_flush
  end
end

#[extern_c(no_unwind, system)]
def gl_clear_thunk(mask: UInt32)
  trusted(reason: "dispatch real GPU vkCmdClearColorImage on host RTX") do
    rast.gl_clear_thunk(mask)
  end
end

#[extern_c(no_unwind, system)]
def gl_draw_arrays_thunk(mode: UInt32, first: Int32, count: Int32)
  _ = mode
  if count < 0_i32
    trusted(reason: "latch GL_INVALID_VALUE on negative draw count") do
      Mem.volatile_write_u32(Mem.addr_of(G_GL_LAST_ERROR), gl.GL_INVALID_VALUE)
    end
    return
  end
  if count > 0_i32
    trusted(reason: "dispatch real GPU glDrawArrays through active GLSL program VkPipeline on host RTX") do
      if !Ffi.null?(G_SHM_SESSION_PTR)
        mut d: FixedArray[UInt32, 6] = FixedArray.filled(0_u32)
        b = Mem.addr_of(d)
        rast.read_viewport_dims(b, Ffi.ptr_add(b, 4), Ffi.ptr_add(b, 8), Ffi.ptr_add(b, 12), Ffi.ptr_add(b, 16), Ffi.ptr_add(b, 20))
        f = if first >= 0_i32 then first.to_u32 else 0_u32 end
        _ = shmb.ogl_gpu_draw_arrays!(
          G_SHM_SESSION_PTR, glsl.active_program_vk_pipeline,
          d[0], d[1], d[2].to_i32, d[3].to_i32, d[4].to_i32, d[5].to_i32, f, count.to_u32
        )
      end
    end
  end
end

#[extern_c(no_unwind, system)]
def gl_draw_elements_thunk(mode: UInt32, count: Int32, idx_type: UInt32, indices: RawPtr)
  _ = (mode, idx_type, indices)
  if count < 0_i32
    trusted(reason: "latch GL_INVALID_VALUE on negative draw count") do
      Mem.volatile_write_u32(Mem.addr_of(G_GL_LAST_ERROR), gl.GL_INVALID_VALUE)
    end
  end
end

#[extern_c(no_unwind, system)]
trusted def wgl_create_context_attribs_arb(hdc: RawPtr, h_share_ctx: RawPtr, attrib_list: RawPtr) -> RawPtr
  if !Ffi.null?(attrib_list)
    mut major: Int32 = 1_i32
    mut minor: Int32 = 0_i32
    mut idx: Int64 = 0
    while idx < 32
      key = Mem.volatile_read_u32(Ffi.ptr_add(attrib_list, idx * 8)).to_i32
      break if key == 0_i32
      val = Mem.volatile_read_u32(Ffi.ptr_add(attrib_list, idx * 8 + 4)).to_i32
      if key == gl.WGL_CONTEXT_MAJOR_VERSION_ARB
        major = val
      elsif key == gl.WGL_CONTEXT_MINOR_VERSION_ARB
        minor = val
      end
      idx += 1
    end
    return Ffi.null if major <= 0_i32 || minor < 0_i32 || major > 4_i32 || (major == 4_i32 && minor > 6_i32)
  end
  # Windows ICD convention: allocate public HGLRC via opengl32!wglCreateContext so opengl32!wglMakeCurrent recognizes it!
  mut mod_name: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
  ext.copy_sv_cstr(Mem.addr_of(mod_name), 16, "opengl32.dll")
  h_ogl = kernel32.get_module_handle_a(Mem.addr_of(mod_name))
  if !Ffi.null?(h_ogl)
    mut fn_name: FixedArray[UInt8, 24] = FixedArray.filled(0_u8)
    ext.copy_sv_cstr(Mem.addr_of(fn_name), 24, "wglCreateContext")
    pfn_create = kernel32.get_proc_address(h_ogl, Mem.addr_of(fn_name))
    if !Ffi.null?(pfn_create)
      hglrc = Ffi.call_system[RawPtr](pfn_create, hdc)
      if !Ffi.null?(hglrc) && !Ffi.null?(h_share_ctx)
        mut sh_name: FixedArray[UInt8, 20] = FixedArray.filled(0_u8)
        ext.copy_sv_cstr(Mem.addr_of(sh_name), 20, "wglShareLists")
        pfn_share = kernel32.get_proc_address(h_ogl, Mem.addr_of(sh_name))
        if !Ffi.null?(pfn_share)
          _ = Ffi.call_system[Int32](pfn_share, h_share_ctx, hglrc)
        end
      end
      return hglrc
    end
  end
  ctx = drv_create_context(hdc)
  if !Ffi.null?(ctx) && !Ffi.null?(h_share_ctx)
    _ = drv_share_lists(h_share_ctx, ctx)
  end
  ctx
end

#[extern_c(no_unwind, system)]
trusted def wgl_make_context_current_arb(draw_hdc: RawPtr, read_hdc: RawPtr, hglrc: RawPtr) -> Int32
  ext.set_current_read_dc!(read_hdc)
  mut mod_name: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
  ext.copy_sv_cstr(Mem.addr_of(mod_name), 16, "opengl32.dll")
  h_ogl = kernel32.get_module_handle_a(Mem.addr_of(mod_name))
  if !Ffi.null?(h_ogl)
    mut fn_name: FixedArray[UInt8, 20] = FixedArray.filled(0_u8)
    ext.copy_sv_cstr(Mem.addr_of(fn_name), 20, "wglMakeCurrent")
    pfn_mc = kernel32.get_proc_address(h_ogl, Mem.addr_of(fn_name))
    if !Ffi.null?(pfn_mc)
      return Ffi.call_system[Int32](pfn_mc, draw_hdc, hglrc)
    end
  end
  if Ffi.null?(hglrc)
    drv_release_context(hglrc)
  else
    tbl = drv_set_context(draw_hdc, hglrc, Ffi.null)
    if Ffi.null?(tbl) then 0_i32 else 1_i32 end
  end
end

def set_proc_table_slot(tbl_base: RawPtr, slot: Int64, fp: RawPtr)
  disp_off = Mem.offset_of[oabi.GlCltProcTable, :gl_dispatch_table]().to_i64
  ptr_sz = Mem.size_of[RawPtr]().to_i64
  write_raw_ptr_at(Ffi.ptr_add(tbl_base, disp_off + slot * ptr_sz), fp)
end

def ensure_proc_table!
  trusted(reason: "populate all 336 entries of GLCLTPROCTABLE with exact x86 __stdcall arg byte counts") do
    return if Mem.volatile_read_u32(Mem.addr_of(G_PROC_TABLE_READY)) != 0_u32
    tbl_base = Mem.addr_of(G_PROC_TABLE)
    Mem.volatile_write_u32(tbl_base, oabi.OPENGL_VERSION_110_ENTRIES)
    i: Int64 = 0
    while i < 336
      set_proc_table_slot(tbl_base, i, rast.gl_noop_fn_for_slot(i))
      i += 1
    end
    set_proc_table_slot(tbl_base, 7, Ffi.fn_addr(rast.gl_begin_thunk))
    set_proc_table_slot(tbl_base, 13, Ffi.fn_addr(rast.gl_color3f_thunk))
    set_proc_table_slot(tbl_base, 29, Ffi.fn_addr(rast.gl_color4f_thunk))
    set_proc_table_slot(tbl_base, 35, Ffi.fn_addr(rast.gl_color4ub_thunk))
    set_proc_table_slot(tbl_base, 43, Ffi.fn_addr(gl_end_thunk))
    set_proc_table_slot(tbl_base, 128, Ffi.fn_addr(rast.gl_vertex2f_thunk))
    set_proc_table_slot(tbl_base, 136, Ffi.fn_addr(rast.gl_vertex3f_thunk))
    set_proc_table_slot(tbl_base, 144, Ffi.fn_addr(rast.gl_vertex4f_thunk))
    set_proc_table_slot(tbl_base, 203, Ffi.fn_addr(gl_clear_thunk))
    set_proc_table_slot(tbl_base, 206, Ffi.fn_addr(rast.gl_clear_color_thunk))
    set_proc_table_slot(tbl_base, 216, Ffi.fn_addr(gl_flush_finish_thunk))
    set_proc_table_slot(tbl_base, 217, Ffi.fn_addr(gl_flush_finish_thunk))
    set_proc_table_slot(tbl_base, 250, Ffi.fn_addr(rast.gl_pixel_storei_thunk))
    set_proc_table_slot(tbl_base, 256, Ffi.fn_addr(rast.gl_read_pixels_thunk))
    set_proc_table_slot(tbl_base, 261, Ffi.fn_addr(gl_get_error_thunk))
    set_proc_table_slot(tbl_base, 263, Ffi.fn_addr(rast.gl_get_integerv_thunk))
    set_proc_table_slot(tbl_base, 275, Ffi.fn_addr(ext.gl_get_string_thunk))
    set_proc_table_slot(tbl_base, 305, Ffi.fn_addr(gl_viewport_thunk))
    set_proc_table_slot(tbl_base, 310, Ffi.fn_addr(gl_draw_arrays_thunk))
    set_proc_table_slot(tbl_base, 311, Ffi.fn_addr(gl_draw_elements_thunk))
    Mem.volatile_write_u32(Mem.addr_of(G_PROC_TABLE_READY), 1_u32)
  end
end

# ============================================================================
# 4. Loader-Lock-Safe DllMain & All 20 Mandatory WGL ICD Drv* Exports
# ============================================================================

#[export("DllMain", cc: "system")]
pub trusted def dll_main(hinst: RawPtr, reason: UInt32, reserved: RawPtr) -> Int32
  if reason == DLL_PROCESS_ATTACH
    trusted(reason: "DllMain loader-lock-safe attach: DisableThreadLibraryCalls + TlsAlloc only") do
      _ = kernel32.disable_thread_library_calls(hinst)
      slot = kernel32.tls_alloc
      Mem.volatile_write_u32(Mem.addr_of(G_TLS_CTX_SLOT), slot)
    end
  elsif reason == DLL_PROCESS_DETACH
    trusted(reason: "DllMain detach: loader-lock-safe teardown (SHM escape only on FreeLibrary; KMD reclaims on ExitProcess)") do
      if Ffi.null?(reserved)
        glsl.destroy_glsl_tables!
        rast.destroy_gpu_state!
        if !Ffi.null?(G_SHM_SESSION_PTR)
          shmb.detach_ogl_shm_session!(G_SHM_SESSION_PTR)
          G_SHM_SESSION_PTR = Ffi.null
          rast.bind_shm_session!(Ffi.null)
        end
      end
      slot = Mem.volatile_read_u32(Mem.addr_of(G_TLS_CTX_SLOT))
      if slot != TLS_OUT_OF_INDEXES
        _ = kernel32.tls_free(slot)
        Mem.volatile_write_u32(Mem.addr_of(G_TLS_CTX_SLOT), TLS_OUT_OF_INDEXES)
      end
    end
  end
  1_i32
end

#[export("DrvValidateVersion", cc: "system")]
pub def drv_validate_version(ul_version: UInt32) -> Int32
  if oabi.drv_version_supported?(ul_version) then 1_i32 else 0_i32 end
end

#[export("DrvSetCallbackProcs", cc: "system")]
pub trusted def drv_set_callback_procs(n_procs: Int32, p_procs: RawPtr)
  _ = p_procs
  if n_procs >= 0_i32
    trusted(reason: "record opengl32.dll callback proc count") do
      Mem.volatile_write_u32(Mem.addr_of(G_CALLBACK_PROCS), n_procs.to_u32)
    end
  end
end

#[export("DrvDescribePixelFormat", cc: "system")]
pub trusted def drv_describe_pixel_format(hdc: RawPtr, i_pixel_format: Int32, n_bytes: UInt32, ppfd: RawPtr) -> Int32
  _ = hdc
  if !Ffi.null?(ppfd) && n_bytes >= 40_u32 && oabi.wgl_pfd_index_valid?(i_pixel_format, wgl.TOTAL_PIXEL_FORMATS)
    pfd = wgl.fill_pfd(i_pixel_format)
    src = Mem.addr_of(pfd)
    i: Int64 = 0
    while i < 40
      trusted(reason: "copy 40-byte PIXELFORMATDESCRIPTOR to caller") do
        Mem.volatile_write_u8(Ffi.ptr_add(ppfd, i), Mem.volatile_read_u8(Ffi.ptr_add(src, i)))
      end
      i += 1
    end
  end
  wgl.TOTAL_PIXEL_FORMATS
end

#[export("DrvSetPixelFormat", cc: "system")]
pub trusted def drv_set_pixel_format(hdc: RawPtr, i_pixel_format: Int32) -> Int32
  return 0_i32 if Ffi.null?(hdc) || !oabi.wgl_pfd_index_valid?(i_pixel_format, wgl.TOTAL_PIXEL_FORMATS)
  trusted(reason: "record active pixel format") do
    Mem.volatile_write_u32(Mem.addr_of(G_CURRENT_PF), i_pixel_format.to_u32)
  end
  1_i32
end

#[export("DrvCreateContext", cc: "system")]
pub trusted def drv_create_context(hdc: RawPtr) -> RawPtr = drv_create_layer_context(hdc, 0_i32)

#[export("DrvCreateLayerContext", cc: "system")]
pub trusted def drv_create_layer_context(hdc: RawPtr, i_layer_plane: Int32) -> RawPtr
  return Ffi.null if Ffi.null?(hdc) || i_layer_plane != 0_i32
  ensure_shm_session!(hdc)
  trusted(reason: "allocate OpenGL ICD context slot in static table") do
    i: Int64 = 0
    while i < 64
      if (ctx_flags_read(i) & 1_u32) == 0_u32
        ctx_flags_write(i, 1_u32)
        ctx_share_write(i, (i + 1).to_u32)
        ctx_vp_w_write(i, 1280_i32)
        ctx_vp_h_write(i, 720_i32)
        cnt = Mem.volatile_read_u32(Mem.addr_of(G_ACTIVE_CTX_COUNT))
        Mem.volatile_write_u32(Mem.addr_of(G_ACTIVE_CTX_COUNT), cnt + 1_u32)
        return id_to_handle((i + 1).to_u32)
      end
      i += 1
    end
    Ffi.null
  end
end

def decrement_active_ctx_count!
  trusted(reason: "decrement active OpenGL context counter safely") do
    cnt = Mem.volatile_read_u32(Mem.addr_of(G_ACTIVE_CTX_COUNT))
    if cnt > 0_u32
      Mem.volatile_write_u32(Mem.addr_of(G_ACTIVE_CTX_COUNT), cnt - 1_u32)
    end
  end
end

#[export("DrvDeleteContext", cc: "system")]
pub trusted def drv_delete_context(dhglrc: RawPtr) -> Int32
  cid = rawptr_to_u32_id(dhglrc)
  return 0_i32 if cid == 0_u32 || cid > 64_u32
  idx = (cid - 1_u32).to_i64
  flags = ctx_flags_read(idx)
  return 0_i32 if (flags & 1_u32) == 0_u32
  if (flags & 2_u32) != 0_u32
    ctx_flags_write(idx, flags | 4_u32)
  else
    ctx_flags_write(idx, 0_u32)
    decrement_active_ctx_count!
  end
  1_i32
end

#[export("DrvSetContext", cc: "system")]
pub trusted def drv_set_context(hdc: RawPtr, dhglrc: RawPtr, pfn_set_proc_table: RawPtr) -> RawPtr
  ensure_proc_table!
  cid = rawptr_to_u32_id(dhglrc)
  return Ffi.null if cid == 0_u32 || cid > 64_u32
  idx = (cid - 1_u32).to_i64
  flags = ctx_flags_read(idx)
  return Ffi.null if (flags & 1_u32) == 0_u32 || (flags & 4_u32) != 0_u32
  # Release any previously bound context on this thread before switching
  trusted(reason: "release previously bound TLS context if switching") do
    slot0 = Mem.volatile_read_u32(Mem.addr_of(G_TLS_CTX_SLOT))
    if slot0 != TLS_OUT_OF_INDEXES
      old_cid = rawptr_to_u32_id(kernel32.tls_get_value(slot0))
      if old_cid >= 1_u32 && old_cid <= 64_u32 && old_cid != cid
        oidx = (old_cid - 1_u32).to_i64
        oflags = ctx_flags_read(oidx)
        if (oflags & 4_u32) != 0_u32
          ctx_flags_write(oidx, 0_u32)
          decrement_active_ctx_count!
        else
          ctx_flags_write(oidx, oflags & (2_u32 ^ 0xFFFFFFFF_u32))
        end
      end
    end
  end
  ctx_flags_write(idx, flags | 2_u32)
  trusted(reason: "bind current context to Win32 TLS slot and query client rect") do
    slot = Mem.volatile_read_u32(Mem.addr_of(G_TLS_CTX_SLOT))
    if slot != TLS_OUT_OF_INDEXES
      _ = kernel32.tls_set_value(slot, dhglrc)
    end
    if !Ffi.null?(hdc)
      hwnd = user32.window_from_dc(hdc)
      if !Ffi.null?(hwnd)
        mut rc = oabi.WinRect.new(left: 0_i32, top: 0_i32, right: 0_i32, bottom: 0_i32)
        rc_ptr = Mem.addr_of(rc)
        if user32.get_client_rect(hwnd, rc_ptr) != 0_i32
          left = Mem.volatile_read_u32(rc_ptr).to_i32
          top = Mem.volatile_read_u32(Ffi.ptr_add(rc_ptr, 4)).to_i32
          right = Mem.volatile_read_u32(Ffi.ptr_add(rc_ptr, 8)).to_i32
          bottom = Mem.volatile_read_u32(Ffi.ptr_add(rc_ptr, 12)).to_i32
          w = right - left
          h = bottom - top
          if w > 0_i32 && h > 0_i32
            ctx_vp_w_write(idx, w)
            ctx_vp_h_write(idx, h)
            _ = rast.ensure_gpu_surface!(w, h)
          end
        end
      end
    end
    _ = rast.ensure_gpu_state_ready!
    tbl_ptr = Mem.addr_of(G_PROC_TABLE)
    if !Ffi.null?(pfn_set_proc_table)
      _ = Ffi.call_system[UInt32](pfn_set_proc_table, tbl_ptr)
    end
    tbl_ptr
  end
end

#[export("DrvReleaseContext", cc: "system")]
pub trusted def drv_release_context(dhglrc: RawPtr) -> Int32
  mut cid = rawptr_to_u32_id(dhglrc)
  trusted(reason: "clear TLS slot and complete deferred delete") do
    slot = Mem.volatile_read_u32(Mem.addr_of(G_TLS_CTX_SLOT))
    if slot != TLS_OUT_OF_INDEXES
      if cid == 0_u32
        cid = rawptr_to_u32_id(kernel32.tls_get_value(slot))
      end
      _ = kernel32.tls_set_value(slot, Ffi.null)
    end
  end
  if cid >= 1_u32 && cid <= 64_u32
    idx = (cid - 1_u32).to_i64
    flags = ctx_flags_read(idx)
    if (flags & 4_u32) != 0_u32
      ctx_flags_write(idx, 0_u32)
      decrement_active_ctx_count!
    else
      ctx_flags_write(idx, flags & (2_u32 ^ 0xFFFFFFFF_u32))
    end
  end
  1_i32
end

#[export("DrvCopyContext", cc: "system")]
pub trusted def drv_copy_context(src: RawPtr, dst: RawPtr, mask: UInt32) -> Int32
  s = rawptr_to_u32_id(src)
  d = rawptr_to_u32_id(dst)
  return 0_i32 if s == 0_u32 || s > 64_u32 || d == 0_u32 || d > 64_u32
  si = (s - 1_u32).to_i64
  di = (d - 1_u32).to_i64
  return 0_i32 if (ctx_flags_read(si) & 1_u32) == 0_u32 || (ctx_flags_read(di) & 1_u32) == 0_u32
  if (mask & 0x00000800_u32) != 0_u32
    ctx_vp_w_write(di, ctx_vp_w_read(si))
    ctx_vp_h_write(di, ctx_vp_h_read(si))
  end
  1_i32
end

#[export("DrvShareLists", cc: "system")]
pub trusted def drv_share_lists(dhglrc1: RawPtr, dhglrc2: RawPtr) -> Int32
  c1 = rawptr_to_u32_id(dhglrc1)
  c2 = rawptr_to_u32_id(dhglrc2)
  return 0_i32 if c1 == 0_u32 || c1 > 64_u32 || c2 == 0_u32 || c2 > 64_u32
  i1 = (c1 - 1_u32).to_i64
  i2 = (c2 - 1_u32).to_i64
  return 0_i32 if (ctx_flags_read(i1) & 1_u32) == 0_u32 || (ctx_flags_read(i2) & 1_u32) == 0_u32
  ctx_share_write(i2, ctx_share_read(i1))
  1_i32
end

#[export("DrvGetProcAddress", cc: "system")]
pub trusted def drv_get_proc_address(lpsz_proc: RawPtr) -> RawPtr
  return Ffi.null if Ffi.null?(lpsz_proc)
  if ext.cstr_eq_sv?(lpsz_proc, "wglGetExtensionsStringARB") then Ffi.fn_addr(ext.wgl_get_extensions_string_arb)
  elsif ext.cstr_eq_sv?(lpsz_proc, "wglGetExtensionsStringEXT") then Ffi.fn_addr(ext.wgl_get_extensions_string_ext)
  elsif ext.cstr_eq_sv?(lpsz_proc, "wglChoosePixelFormatARB") then Ffi.fn_addr(ext.wgl_choose_pixel_format_arb)
  elsif ext.cstr_eq_sv?(lpsz_proc, "wglGetPixelFormatAttribivARB") then Ffi.fn_addr(ext.wgl_get_pixel_format_attrib_iv_arb)
  elsif ext.cstr_eq_sv?(lpsz_proc, "wglGetPixelFormatAttribfvARB") then Ffi.fn_addr(ext.wgl_get_pixel_format_attrib_fv_arb)
  elsif ext.cstr_eq_sv?(lpsz_proc, "wglCreateContextAttribsARB") then Ffi.fn_addr(wgl_create_context_attribs_arb)
  elsif ext.cstr_eq_sv?(lpsz_proc, "wglSwapIntervalEXT") then Ffi.fn_addr(ext.wgl_swap_interval_ext)
  elsif ext.cstr_eq_sv?(lpsz_proc, "wglGetSwapIntervalEXT") then Ffi.fn_addr(ext.wgl_get_swap_interval_ext)
  elsif ext.cstr_eq_sv?(lpsz_proc, "wglCreatePbufferARB") then Ffi.fn_addr(ext.wgl_create_pbuffer_arb)
  elsif ext.cstr_eq_sv?(lpsz_proc, "wglGetPbufferDCARB") then Ffi.fn_addr(ext.wgl_get_pbuffer_dc_arb)
  elsif ext.cstr_eq_sv?(lpsz_proc, "wglReleasePbufferDCARB") then Ffi.fn_addr(ext.wgl_release_pbuffer_dc_arb)
  elsif ext.cstr_eq_sv?(lpsz_proc, "wglDestroyPbufferARB") then Ffi.fn_addr(ext.wgl_destroy_pbuffer_arb)
  elsif ext.cstr_eq_sv?(lpsz_proc, "wglQueryPbufferARB") then Ffi.fn_addr(ext.wgl_query_pbuffer_arb)
  elsif ext.cstr_eq_sv?(lpsz_proc, "wglMakeContextCurrentARB") then Ffi.fn_addr(wgl_make_context_current_arb)
  elsif ext.cstr_eq_sv?(lpsz_proc, "wglGetCurrentReadDCARB") then Ffi.fn_addr(ext.wgl_get_current_read_dc_arb)
  elsif ext.cstr_eq_sv?(lpsz_proc, "wglDXOpenDeviceNV") then Ffi.fn_addr(ext.wgl_dx_open_device_nv)
  elsif ext.cstr_eq_sv?(lpsz_proc, "wglDXCloseDeviceNV") then Ffi.fn_addr(ext.wgl_dx_close_device_nv)
  elsif ext.cstr_eq_sv?(lpsz_proc, "wglDXRegisterObjectNV") then Ffi.fn_addr(ext.wgl_dx_register_object_nv)
  elsif ext.cstr_eq_sv?(lpsz_proc, "wglDXUnregisterObjectNV") then Ffi.fn_addr(ext.wgl_dx_unregister_object_nv)
  elsif ext.cstr_eq_sv?(lpsz_proc, "wglDXLockObjectsNV") then Ffi.fn_addr(ext.wgl_dx_lock_objects_nv)
  elsif ext.cstr_eq_sv?(lpsz_proc, "wglDXUnlockObjectsNV") then Ffi.fn_addr(ext.wgl_dx_unlock_objects_nv)
  elsif ext.cstr_eq_sv?(lpsz_proc, "wglDXSetResourceShareHandleNV") then Ffi.fn_addr(ext.wgl_dx_set_share_handle_nv)
  elsif ext.cstr_eq_sv?(lpsz_proc, "wglDXObjectAccessNV") then Ffi.fn_addr(ext.wgl_dx_object_access_nv)
  elsif ext.cstr_eq_sv?(lpsz_proc, "glCreateShader") then Ffi.fn_addr(glsl.gl_create_shader_thunk)
  elsif ext.cstr_eq_sv?(lpsz_proc, "glShaderSource") then Ffi.fn_addr(glsl.gl_shader_source_thunk)
  elsif ext.cstr_eq_sv?(lpsz_proc, "glCompileShader") then Ffi.fn_addr(glsl.gl_compile_shader_thunk)
  elsif ext.cstr_eq_sv?(lpsz_proc, "glGetShaderiv") then Ffi.fn_addr(glsl.gl_get_shaderiv_thunk)
  elsif ext.cstr_eq_sv?(lpsz_proc, "glDeleteShader") then Ffi.fn_addr(glsl.gl_delete_shader_thunk)
  elsif ext.cstr_eq_sv?(lpsz_proc, "glCreateProgram") then Ffi.fn_addr(glsl.gl_create_program_thunk)
  elsif ext.cstr_eq_sv?(lpsz_proc, "glAttachShader") then Ffi.fn_addr(glsl.gl_attach_shader_thunk)
  elsif ext.cstr_eq_sv?(lpsz_proc, "glLinkProgram") then Ffi.fn_addr(glsl.gl_link_program_thunk)
  elsif ext.cstr_eq_sv?(lpsz_proc, "glGetProgramiv") then Ffi.fn_addr(glsl.gl_get_programiv_thunk)
  elsif ext.cstr_eq_sv?(lpsz_proc, "glUseProgram") then Ffi.fn_addr(glsl.gl_use_program_thunk)
  elsif ext.cstr_eq_sv?(lpsz_proc, "glDeleteProgram") then Ffi.fn_addr(glsl.gl_delete_program_thunk)
  elsif ext.cstr_eq_sv?(lpsz_proc, "glGenVertexArrays") then Ffi.fn_addr(glsl.gl_gen_vertex_arrays_thunk)
  elsif ext.cstr_eq_sv?(lpsz_proc, "glBindVertexArray") then Ffi.fn_addr(glsl.gl_bind_vertex_array_thunk)
  elsif ext.cstr_eq_sv?(lpsz_proc, "glDeleteVertexArrays") then Ffi.fn_addr(glsl.gl_delete_vertex_arrays_thunk)
  elsif ext.cstr_eq_sv?(lpsz_proc, "glDrawArrays") then Ffi.fn_addr(gl_draw_arrays_thunk)
  else Ffi.null
  end
end

#[export("DrvSwapBuffers", cc: "system")]
pub trusted def drv_swap_buffers(hdc: RawPtr) -> Int32
  return 0_i32 if Ffi.null?(hdc)
  trusted(reason: "flush HCMD on live SHM CmdRing, emit 48B WDDM sync token, and flush GDI") do
    seq = Mem.volatile_read_u64(Mem.addr_of(G_PRESENT_SEQ))
    Mem.volatile_write_u64(Mem.addr_of(G_PRESENT_SEQ), seq + 1_u64)
    if !Ffi.null?(G_SHM_SESSION_PTR)
      _ = shmb.session_flush_and_build_present_token!(G_SHM_SESSION_PTR, 0x2_0001_u64, ext.wgl_get_swap_interval_ext)
    end
    _ = gdi32.gdi_flush
  end
  1_i32
end

#[export("DrvSwapLayerBuffers", cc: "system")]
pub trusted def drv_swap_layer_buffers(hdc: RawPtr, fu_planes: UInt32) -> Int32
  _ = fu_planes
  drv_swap_buffers(hdc)
end

#[export("DrvPresentBuffers", cc: "system")]
pub trusted def drv_present_buffers(hdc: RawPtr, p_present_data: RawPtr) -> Int32
  return 0_i32 if Ffi.null?(hdc) || Ffi.null?(p_present_data)
  drv_swap_buffers(hdc)
end

#[export("DrvDescribeLayerPlane", cc: "system")]
pub trusted def drv_describe_layer_plane(hdc: RawPtr, i_pf: Int32, i_plane: Int32, n_bytes: UInt32, plpd: RawPtr) -> Int32
  _ = (hdc, i_pf, i_plane, n_bytes, plpd)
  0_i32
end

#[export("DrvSetLayerPaletteEntries", cc: "system")]
pub trusted def drv_set_layer_palette_entries(hdc: RawPtr, i_plane: Int32, i_start: Int32, c_entries: Int32, pcr: RawPtr) -> Int32
  _ = (hdc, i_plane, i_start, c_entries, pcr)
  0_i32
end

#[export("DrvGetLayerPaletteEntries", cc: "system")]
pub trusted def drv_get_layer_palette_entries(hdc: RawPtr, i_plane: Int32, i_start: Int32, c_entries: Int32, pcr: RawPtr) -> Int32
  _ = (hdc, i_plane, i_start, c_entries, pcr)
  0_i32
end

#[export("DrvRealizeLayerPalette", cc: "system")]
pub trusted def drv_realize_layer_palette(hdc: RawPtr, i_plane: Int32, b_realize: Int32) -> Int32
  _ = (hdc, i_plane, b_realize)
  0_i32
end

#[export("DrvNotify", cc: "system")]
pub trusted def drv_notify(hdc: RawPtr, ul_event: UInt32, p_data: RawPtr)
  _ = (hdc, ul_event, p_data)
end

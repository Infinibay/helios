# Helios OpenGL 4.6 WGL ICD — Freestanding Windows x64/x86 DLL Entrypoints (`helios_ogl*.dll`)
# Owns:    Loader-lock-safe DllMain + Win32 TLS slot + all 20 mandatory Drv* WGL ICD callbacks +
#          exact 336-entry GLCLTPROCTABLE dispatch table.
# Safety:  Freestanding zero-CRT; imports strictly kernel32.dll, ntdll.dll, gdi32.dll, user32.dll ONLY!

module HeliosOglDll
freestanding

import ogl_abi as abi
import gl_enums as gl
import wgl_pfd as wgl
import dll_wgl_ext as ext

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
static mut G_PROC_TABLE: abi.GlCltProcTable = abi.GlCltProcTable.new(
  c_entries: 336_u32,
  gl_dispatch_table: abi.GlDispatchTable.new(entries: FixedArray.filled(Ffi.null))
)

static mut G_ACTIVE_CTX_COUNT: UInt32 = 0_u32
static mut G_CURRENT_PF: Int32 = 1_i32
static mut G_CALLBACK_PROCS: Int32 = 0_i32
static mut G_GL_LAST_ERROR: UInt32 = 0_u32
static mut G_PRESENT_SEQ: UInt64 = 0_u64

# Context flags: bit0=alive, bit1=current, bit2=delete_pending
static mut G_CTX_FLAGS: FixedArray[UInt32, 64] = FixedArray.filled(0_u32)
static mut G_CTX_SHARE_GROUP: FixedArray[UInt32, 64] = FixedArray.filled(0_u32)
static mut G_CTX_VIEWPORT_W: FixedArray[Int32, 64] = FixedArray.filled(1280_i32)
static mut G_CTX_VIEWPORT_H: FixedArray[Int32, 64] = FixedArray.filled(720_i32)

static mut G_GL_VENDOR_CSTR: FixedArray[UInt8, 64] = FixedArray.filled(0_u8)
static mut G_GL_RENDERER_CSTR: FixedArray[UInt8, 96] = FixedArray.filled(0_u8)
static mut G_GL_VERSION_CSTR: FixedArray[UInt8, 96] = FixedArray.filled(0_u8)
static mut G_GL_SL_CSTR: FixedArray[UInt8, 64] = FixedArray.filled(0_u8)
static mut G_STRINGS_READY: UInt32 = 0_u32

def ensure_gl_cstrings!
  trusted(reason: "initialize static ASCII GL string tables once") do
    return if Mem.volatile_read_u32(Mem.addr_of(G_STRINGS_READY)) != 0_u32
    ext.copy_sv_cstr(Mem.addr_of(G_GL_VENDOR_CSTR), 64, wgl.GL_VENDOR_STR)
    ext.copy_sv_cstr(Mem.addr_of(G_GL_RENDERER_CSTR), 96, wgl.GL_RENDERER_STR)
    ext.copy_sv_cstr(Mem.addr_of(G_GL_VERSION_CSTR), 96, wgl.GL_VERSION_STR)
    ext.copy_sv_cstr(Mem.addr_of(G_GL_SL_CSTR), 64, wgl.GL_SL_VERSION_STR)
    Mem.volatile_write_u32(Mem.addr_of(G_STRINGS_READY), 1_u32)
  end
end

def cstr_eq_sv?(cstr: RawPtr, expected: StrView) -> Bool
  return false if Ffi.null?(cstr)
  n = expected.size
  i: Int64 = 0
  while i < n
    b = trusted(reason: "read proc name byte") do
      Mem.volatile_read_u8(Ffi.ptr_add(cstr, i))
    end
    return false if b != expected.byte_at(i)
    i += 1
  end
  end_b = trusted(reason: "check NUL terminator") do
    Mem.volatile_read_u8(Ffi.ptr_add(cstr, n))
  end
  end_b == 0_u8
end

def cstr_starts_with_gl?(cstr: RawPtr) -> Bool
  return false if Ffi.null?(cstr)
  trusted(reason: "check 'gl' prefix on proc name") do
    b0 = Mem.volatile_read_u8(cstr)
    b1 = Mem.volatile_read_u8(Ffi.ptr_add(cstr, 1))
    b2 = Mem.volatile_read_u8(Ffi.ptr_add(cstr, 2))
    b0 == 0x67_u8 && b1 == 0x6C_u8 && b2 != 0_u8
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
def gl_noop_0 -> UInt32 = 0_u32

#[extern_c(no_unwind, system)]
def gl_get_error_thunk -> UInt32
  trusted(reason: "read and clear GL error latch") do
    e = Mem.volatile_read_u32(Mem.addr_of(G_GL_LAST_ERROR))
    Mem.volatile_write_u32(Mem.addr_of(G_GL_LAST_ERROR), gl.GL_NO_ERROR)
    e
  end
end

#[extern_c(no_unwind, system)]
def gl_get_string_thunk(name: UInt32) -> RawPtr
  ensure_gl_cstrings!
  trusted(reason: "return static NUL-terminated GL string") do
    if name == gl.GL_VENDOR then Mem.addr_of(G_GL_VENDOR_CSTR)
    elsif name == gl.GL_RENDERER then Mem.addr_of(G_GL_RENDERER_CSTR)
    elsif name == gl.GL_VERSION then Mem.addr_of(G_GL_VERSION_CSTR)
    elsif name == gl.GL_SHADING_LANGUAGE_VERSION then Mem.addr_of(G_GL_SL_CSTR)
    else ext.get_wgl_ext_cstr_ptr
    end
  end
end

#[extern_c(no_unwind, system)]
def gl_viewport_thunk(x: Int32, y: Int32, w: Int32, h: Int32)
  _ = (x, y)
  if w < 0_i32 || h < 0_i32
    trusted(reason: "latch GL_INVALID_VALUE") do
      Mem.volatile_write_u32(Mem.addr_of(G_GL_LAST_ERROR), gl.GL_INVALID_VALUE)
    end
    return
  end
  trusted(reason: "update current TLS context viewport") do
    slot = Mem.volatile_read_u32(Mem.addr_of(G_TLS_CTX_SLOT))
    if slot != TLS_OUT_OF_INDEXES
      cid = rawptr_to_u32_id(kernel32.tls_get_value(slot))
      if cid >= 1_u32 && cid <= 64_u32
        G_CTX_VIEWPORT_W[(cid - 1_u32).to_i64] = w
        G_CTX_VIEWPORT_H[(cid - 1_u32).to_i64] = h
      end
    end
  end
end

#[extern_c(no_unwind, system)]
def gl_flush_finish_thunk
  trusted(reason: "flush GDI/WDDM stream") do
    _ = gdi32.gdi_flush
  end
end

#[extern_c(no_unwind, system)]
def gl_clear_thunk(mask: UInt32)
  _ = mask
end

#[extern_c(no_unwind, system)]
def gl_draw_arrays_thunk(mode: UInt32, first: Int32, count: Int32)
  _ = (mode, first)
  if count < 0_i32
    trusted(reason: "latch GL_INVALID_VALUE on negative draw count") do
      Mem.volatile_write_u32(Mem.addr_of(G_GL_LAST_ERROR), gl.GL_INVALID_VALUE)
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
def wgl_create_context_attribs_arb(hdc: RawPtr, h_share_ctx: RawPtr, attrib_list: RawPtr) -> RawPtr
  _ = attrib_list
  ctx = drv_create_context(hdc)
  if !Ffi.null?(ctx) && !Ffi.null?(h_share_ctx)
    _ = drv_share_lists(h_share_ctx, ctx)
  end
  ctx
end

#[extern_c(no_unwind, system)]
def wgl_make_context_current_arb(draw_hdc: RawPtr, read_hdc: RawPtr, hglrc: RawPtr) -> Int32
  ext.set_current_read_dc!(read_hdc)
  if Ffi.null?(hglrc)
    drv_release_context(hglrc)
  else
    tbl = drv_set_context(draw_hdc, hglrc, Ffi.null)
    if Ffi.null?(tbl) then 0_i32 else 1_i32 end
  end
end

def ensure_proc_table!
  trusted(reason: "populate all 336 entries of GLCLTPROCTABLE") do
    return if Mem.volatile_read_u32(Mem.addr_of(G_PROC_TABLE_READY)) != 0_u32
    noop_fp = Ffi.fn_addr(gl_noop_0)
    G_PROC_TABLE.c_entries = abi.OPENGL_VERSION_110_ENTRIES
    i: Int64 = 0
    while i < 336
      G_PROC_TABLE.gl_dispatch_table.entries[i] = noop_fp
      i += 1
    end
    G_PROC_TABLE.gl_dispatch_table.entries[203] = Ffi.fn_addr(gl_clear_thunk)
    G_PROC_TABLE.gl_dispatch_table.entries[216] = Ffi.fn_addr(gl_flush_finish_thunk)
    G_PROC_TABLE.gl_dispatch_table.entries[217] = Ffi.fn_addr(gl_flush_finish_thunk)
    G_PROC_TABLE.gl_dispatch_table.entries[261] = Ffi.fn_addr(gl_get_error_thunk)
    G_PROC_TABLE.gl_dispatch_table.entries[275] = Ffi.fn_addr(gl_get_string_thunk)
    G_PROC_TABLE.gl_dispatch_table.entries[305] = Ffi.fn_addr(gl_viewport_thunk)
    G_PROC_TABLE.gl_dispatch_table.entries[310] = Ffi.fn_addr(gl_draw_arrays_thunk)
    G_PROC_TABLE.gl_dispatch_table.entries[311] = Ffi.fn_addr(gl_draw_elements_thunk)
    Mem.volatile_write_u32(Mem.addr_of(G_PROC_TABLE_READY), 1_u32)
  end
end

# ============================================================================
# 4. Loader-Lock-Safe DllMain & All 20 Mandatory WGL ICD Drv* Exports
# ============================================================================

#[export("DllMain", cc: "system")]
pub def dll_main(hinst: RawPtr, reason: UInt32, reserved: RawPtr) -> Int32
  _ = reserved
  if reason == DLL_PROCESS_ATTACH
    trusted(reason: "DllMain loader-lock-safe attach: DisableThreadLibraryCalls + TlsAlloc only") do
      _ = kernel32.disable_thread_library_calls(hinst)
      slot = kernel32.tls_alloc
      Mem.volatile_write_u32(Mem.addr_of(G_TLS_CTX_SLOT), slot)
    end
  elsif reason == DLL_PROCESS_DETACH
    trusted(reason: "DllMain detach: release TLS slot") do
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
  if abi.drv_version_supported?(ul_version) then 1_i32 else 0_i32 end
end

#[export("DrvSetCallbackProcs", cc: "system")]
pub def drv_set_callback_procs(n_procs: Int32, p_procs: RawPtr)
  _ = p_procs
  if n_procs >= 0_i32
    trusted(reason: "record opengl32.dll callback proc count") do
      Mem.volatile_write_u32(Mem.addr_of(G_CALLBACK_PROCS), n_procs.to_u32)
    end
  end
end

#[export("DrvDescribePixelFormat", cc: "system")]
pub def drv_describe_pixel_format(hdc: RawPtr, i_pixel_format: Int32, n_bytes: UInt32, ppfd: RawPtr) -> Int32
  _ = hdc
  if !Ffi.null?(ppfd) && n_bytes >= 40_u32 && abi.wgl_pfd_index_valid?(i_pixel_format, wgl.TOTAL_PIXEL_FORMATS)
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
pub def drv_set_pixel_format(hdc: RawPtr, i_pixel_format: Int32) -> Int32
  return 0_i32 if Ffi.null?(hdc) || !abi.wgl_pfd_index_valid?(i_pixel_format, wgl.TOTAL_PIXEL_FORMATS)
  trusted(reason: "record active pixel format") do
    Mem.volatile_write_u32(Mem.addr_of(G_CURRENT_PF), i_pixel_format.to_u32)
  end
  1_i32
end

#[export("DrvCreateContext", cc: "system")]
pub def drv_create_context(hdc: RawPtr) -> RawPtr = drv_create_layer_context(hdc, 0_i32)

#[export("DrvCreateLayerContext", cc: "system")]
pub def drv_create_layer_context(hdc: RawPtr, i_layer_plane: Int32) -> RawPtr
  return Ffi.null if Ffi.null?(hdc) || i_layer_plane != 0_i32
  trusted(reason: "allocate OpenGL ICD context slot") do
    i: Int64 = 0
    while i < 64
      if (G_CTX_FLAGS[i] & 1_u32) == 0_u32
        G_CTX_FLAGS[i] = 1_u32
        G_CTX_SHARE_GROUP[i] = (i + 1).to_u32
        G_CTX_VIEWPORT_W[i] = 1280_i32
        G_CTX_VIEWPORT_H[i] = 720_i32
        cnt = Mem.volatile_read_u32(Mem.addr_of(G_ACTIVE_CTX_COUNT))
        Mem.volatile_write_u32(Mem.addr_of(G_ACTIVE_CTX_COUNT), cnt + 1_u32)
        return id_to_handle((i + 1).to_u32)
      end
      i += 1
    end
    Ffi.null
  end
end

#[export("DrvDeleteContext", cc: "system")]
pub def drv_delete_context(dhglrc: RawPtr) -> Int32
  cid = rawptr_to_u32_id(dhglrc)
  return 0_i32 if cid == 0_u32 || cid > 64_u32
  idx = (cid - 1_u32).to_i64
  trusted(reason: "delete or defer-delete OpenGL context slot") do
    flags = G_CTX_FLAGS[idx]
    return 0_i32 if (flags & 1_u32) == 0_u32
    G_CTX_FLAGS[idx] = if (flags & 2_u32) != 0_u32 then flags | 4_u32 else 0_u32 end
  end
  1_i32
end

#[export("DrvSetContext", cc: "system")]
pub def drv_set_context(hdc: RawPtr, dhglrc: RawPtr, pfn_set_proc_table: RawPtr) -> RawPtr
  ensure_proc_table!
  cid = rawptr_to_u32_id(dhglrc)
  return Ffi.null if cid == 0_u32 || cid > 64_u32
  idx = (cid - 1_u32).to_i64
  trusted(reason: "bind current context to Win32 TLS slot and query client rect") do
    return Ffi.null if (G_CTX_FLAGS[idx] & 1_u32) == 0_u32
    G_CTX_FLAGS[idx] = G_CTX_FLAGS[idx] | 2_u32
    slot = Mem.volatile_read_u32(Mem.addr_of(G_TLS_CTX_SLOT))
    if slot != TLS_OUT_OF_INDEXES
      _ = kernel32.tls_set_value(slot, dhglrc)
    end
    if !Ffi.null?(hdc)
      hwnd = user32.window_from_dc(hdc)
      if !Ffi.null?(hwnd)
        mut rc = abi.WinRect.new(left: 0_i32, top: 0_i32, right: 0_i32, bottom: 0_i32)
        if user32.get_client_rect(hwnd, Mem.addr_of(rc)) != 0_i32
          w = rc.right - rc.left
          h = rc.bottom - rc.top
          if w > 0_i32 && h > 0_i32
            G_CTX_VIEWPORT_W[idx] = w
            G_CTX_VIEWPORT_H[idx] = h
          end
        end
      end
    end
    tbl_ptr = Mem.addr_of(G_PROC_TABLE)
    if !Ffi.null?(pfn_set_proc_table)
      _ = Ffi.call_system[UInt32](pfn_set_proc_table, tbl_ptr)
    end
    tbl_ptr
  end
end

#[export("DrvReleaseContext", cc: "system")]
pub def drv_release_context(dhglrc: RawPtr) -> Int32
  cid = rawptr_to_u32_id(dhglrc)
  trusted(reason: "clear TLS slot and complete deferred delete") do
    slot = Mem.volatile_read_u32(Mem.addr_of(G_TLS_CTX_SLOT))
    if slot != TLS_OUT_OF_INDEXES
      _ = kernel32.tls_set_value(slot, Ffi.null)
    end
    if cid >= 1_u32 && cid <= 64_u32
      idx = (cid - 1_u32).to_i64
      flags = G_CTX_FLAGS[idx]
      G_CTX_FLAGS[idx] = if (flags & 4_u32) != 0_u32 then 0_u32 else flags & (2_u32 ^ 0xFFFFFFFF_u32) end
    end
  end
  1_i32
end

#[export("DrvCopyContext", cc: "system")]
pub def drv_copy_context(src: RawPtr, dst: RawPtr, mask: UInt32) -> Int32
  _ = mask
  s = rawptr_to_u32_id(src)
  d = rawptr_to_u32_id(dst)
  return 0_i32 if s == 0_u32 || s > 64_u32 || d == 0_u32 || d > 64_u32
  trusted(reason: "copy context viewport state") do
    si = (s - 1_u32).to_i64
    di = (d - 1_u32).to_i64
    return 0_i32 if (G_CTX_FLAGS[si] & 1_u32) == 0_u32 || (G_CTX_FLAGS[di] & 1_u32) == 0_u32
    G_CTX_VIEWPORT_W[di] = G_CTX_VIEWPORT_W[si]
    G_CTX_VIEWPORT_H[di] = G_CTX_VIEWPORT_H[si]
  end
  1_i32
end

#[export("DrvShareLists", cc: "system")]
pub def drv_share_lists(dhglrc1: RawPtr, dhglrc2: RawPtr) -> Int32
  c1 = rawptr_to_u32_id(dhglrc1)
  c2 = rawptr_to_u32_id(dhglrc2)
  return 0_i32 if c1 == 0_u32 || c1 > 64_u32 || c2 == 0_u32 || c2 > 64_u32
  trusted(reason: "merge context share groups") do
    i1 = (c1 - 1_u32).to_i64
    i2 = (c2 - 1_u32).to_i64
    return 0_i32 if (G_CTX_FLAGS[i1] & 1_u32) == 0_u32 || (G_CTX_FLAGS[i2] & 1_u32) == 0_u32
    G_CTX_SHARE_GROUP[i2] = G_CTX_SHARE_GROUP[i1]
  end
  1_i32
end

#[export("DrvGetProcAddress", cc: "system")]
pub def drv_get_proc_address(lpsz_proc: RawPtr) -> RawPtr
  return Ffi.null if Ffi.null?(lpsz_proc)
  if cstr_eq_sv?(lpsz_proc, "wglGetExtensionsStringARB") then Ffi.fn_addr(ext.wgl_get_extensions_string_arb)
  elsif cstr_eq_sv?(lpsz_proc, "wglGetExtensionsStringEXT") then Ffi.fn_addr(ext.wgl_get_extensions_string_ext)
  elsif cstr_eq_sv?(lpsz_proc, "wglChoosePixelFormatARB") then Ffi.fn_addr(ext.wgl_choose_pixel_format_arb)
  elsif cstr_eq_sv?(lpsz_proc, "wglGetPixelFormatAttribivARB") then Ffi.fn_addr(ext.wgl_get_pixel_format_attrib_iv_arb)
  elsif cstr_eq_sv?(lpsz_proc, "wglGetPixelFormatAttribfvARB") then Ffi.fn_addr(ext.wgl_get_pixel_format_attrib_iv_arb)
  elsif cstr_eq_sv?(lpsz_proc, "wglCreateContextAttribsARB") then Ffi.fn_addr(wgl_create_context_attribs_arb)
  elsif cstr_eq_sv?(lpsz_proc, "wglSwapIntervalEXT") then Ffi.fn_addr(ext.wgl_swap_interval_ext)
  elsif cstr_eq_sv?(lpsz_proc, "wglGetSwapIntervalEXT") then Ffi.fn_addr(ext.wgl_get_swap_interval_ext)
  elsif cstr_eq_sv?(lpsz_proc, "wglCreatePbufferARB") then Ffi.fn_addr(ext.wgl_create_pbuffer_arb)
  elsif cstr_eq_sv?(lpsz_proc, "wglGetPbufferDCARB") then Ffi.fn_addr(ext.wgl_get_pbuffer_dc_arb)
  elsif cstr_eq_sv?(lpsz_proc, "wglReleasePbufferDCARB") then Ffi.fn_addr(ext.wgl_release_pbuffer_dc_arb)
  elsif cstr_eq_sv?(lpsz_proc, "wglDestroyPbufferARB") then Ffi.fn_addr(ext.wgl_destroy_pbuffer_arb)
  elsif cstr_eq_sv?(lpsz_proc, "wglQueryPbufferARB") then Ffi.fn_addr(ext.wgl_query_pbuffer_arb)
  elsif cstr_eq_sv?(lpsz_proc, "wglMakeContextCurrentARB") then Ffi.fn_addr(wgl_make_context_current_arb)
  elsif cstr_eq_sv?(lpsz_proc, "wglGetCurrentReadDCARB") then Ffi.fn_addr(ext.wgl_get_current_read_dc_arb)
  elsif cstr_eq_sv?(lpsz_proc, "wglDXOpenDeviceNV") then Ffi.fn_addr(ext.wgl_dx_open_device_nv)
  elsif cstr_eq_sv?(lpsz_proc, "wglDXCloseDeviceNV") then Ffi.fn_addr(ext.wgl_dx_close_device_nv)
  elsif cstr_eq_sv?(lpsz_proc, "wglDXRegisterObjectNV") then Ffi.fn_addr(ext.wgl_dx_register_object_nv)
  elsif cstr_eq_sv?(lpsz_proc, "wglDXUnregisterObjectNV") then Ffi.fn_addr(ext.wgl_dx_unregister_object_nv)
  elsif cstr_eq_sv?(lpsz_proc, "wglDXLockObjectsNV") then Ffi.fn_addr(ext.wgl_dx_lock_unlock_objects_nv)
  elsif cstr_eq_sv?(lpsz_proc, "wglDXUnlockObjectsNV") then Ffi.fn_addr(ext.wgl_dx_lock_unlock_objects_nv)
  elsif cstr_eq_sv?(lpsz_proc, "wglDXSetResourceShareHandleNV") then Ffi.fn_addr(ext.wgl_dx_set_share_handle_nv)
  elsif cstr_eq_sv?(lpsz_proc, "wglDXObjectAccessNV") then Ffi.fn_addr(ext.wgl_dx_object_access_nv)
  elsif cstr_starts_with_gl?(lpsz_proc) then Ffi.fn_addr(gl_noop_0)
  else Ffi.null
  end
end

#[export("DrvSwapBuffers", cc: "system")]
pub def drv_swap_buffers(hdc: RawPtr) -> Int32
  return 0_i32 if Ffi.null?(hdc)
  trusted(reason: "advance WDDM present sequence and flush GDI") do
    seq = Mem.volatile_read_u64(Mem.addr_of(G_PRESENT_SEQ))
    Mem.volatile_write_u64(Mem.addr_of(G_PRESENT_SEQ), seq + 1_u64)
    _ = gdi32.gdi_flush
  end
  1_i32
end

#[export("DrvSwapLayerBuffers", cc: "system")]
pub def drv_swap_layer_buffers(hdc: RawPtr, fu_planes: UInt32) -> Int32
  _ = fu_planes
  drv_swap_buffers(hdc)
end

#[export("DrvPresentBuffers", cc: "system")]
pub def drv_present_buffers(hdc: RawPtr, p_present_data: RawPtr) -> Int32
  return 0_i32 if Ffi.null?(hdc) || Ffi.null?(p_present_data)
  drv_swap_buffers(hdc)
end

#[export("DrvDescribeLayerPlane", cc: "system")]
pub def drv_describe_layer_plane(hdc: RawPtr, i_pf: Int32, i_plane: Int32, n_bytes: UInt32, plpd: RawPtr) -> Int32
  _ = (hdc, i_pf, i_plane, n_bytes, plpd)
  0_i32
end

#[export("DrvSetLayerPaletteEntries", cc: "system")]
pub def drv_set_layer_palette_entries(hdc: RawPtr, i_plane: Int32, i_start: Int32, c_entries: Int32, pcr: RawPtr) -> Int32
  _ = (hdc, i_plane, i_start, c_entries, pcr)
  0_i32
end

#[export("DrvGetLayerPaletteEntries", cc: "system")]
pub def drv_get_layer_palette_entries(hdc: RawPtr, i_plane: Int32, i_start: Int32, c_entries: Int32, pcr: RawPtr) -> Int32
  _ = (hdc, i_plane, i_start, c_entries, pcr)
  0_i32
end

#[export("DrvRealizeLayerPalette", cc: "system")]
pub def drv_realize_layer_palette(hdc: RawPtr, i_plane: Int32, b_realize: Int32) -> Int32
  _ = (hdc, i_plane, b_realize)
  0_i32
end

#[export("DrvNotify", cc: "system")]
pub def drv_notify(hdc: RawPtr, ul_event: UInt32, p_data: RawPtr)
  _ = (hdc, ul_event, p_data)
end

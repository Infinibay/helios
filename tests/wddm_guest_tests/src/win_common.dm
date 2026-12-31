# WDDM Guest Tests — Shared Freestanding Win32 / COM / Console Helpers (`no_alloc`)
# Owns:    kernel32/user32 imports, COM vtable lookup & Release, hidden HWND creation,
#          zero-CRT stdout JSON output, C-string ASCII helpers, and arch string selection.
# Flow:    Imported by all 4 Windows guest test `.exe` entrypoints (`x64` and `x86`).
# Failure: All helpers check null pointers safely and return false/null without crashing.

module WddmGuestWinCommon
no_alloc

import validation as val
import win_dxgi_d3d_abi as wabi

# ============================================================================
# 1. Core Win32 Imports (`kernel32.dll` & `user32.dll`, cc: :system)
# ============================================================================

extern_spec("kernel32", link: "kernel32", allocator: :none, cc: :system)
  def get_std_handle(n_std_handle: UInt32) -> RawPtr as "GetStdHandle"
  def write_file(
    borrows h_file: RawPtr,
    borrows lp_buf: RawPtr,
    n_bytes: UInt32,
    borrows_mut lp_written: RawPtr,
    borrows lp_overlapped: RawPtr
  ) -> Int32 as "WriteFile"
  def exit_process(u_exit_code: UInt32) as "ExitProcess"
  def get_module_handle_a(borrows lp_name: RawPtr) -> RawPtr as "GetModuleHandleA"
  def load_library_a(borrows lp_name: RawPtr) -> RawPtr as "LoadLibraryA"
  def get_proc_address(borrows h_mod: RawPtr, borrows lp_name: RawPtr) -> RawPtr as "GetProcAddress"
  def create_event_a(
    borrows lp_attr: RawPtr,
    b_manual_reset: Int32,
    b_initial_state: Int32,
    borrows lp_name: RawPtr
  ) -> RawPtr as "CreateEventA"
  def wait_for_single_object(borrows h_handle: RawPtr, dw_ms: UInt32) -> UInt32 as "WaitForSingleObject"
  def close_handle(borrows h_obj: RawPtr) -> Int32 as "CloseHandle"
  def sleep(dw_ms: UInt32) as "Sleep"
  def get_command_line_a -> RawPtr as "GetCommandLineA"
  def get_module_file_name_a(borrows h_mod: RawPtr, borrows_mut lp_buf: RawPtr, n_size: UInt32) -> UInt32 as "GetModuleFileNameA"
  def create_process_a(
    borrows lp_app: RawPtr,
    borrows_mut lp_cmd: RawPtr,
    borrows lp_pa: RawPtr,
    borrows lp_ta: RawPtr,
    b_inherit: Int32,
    dw_flags: UInt32,
    borrows lp_env: RawPtr,
    borrows lp_cwd: RawPtr,
    borrows lp_si: RawPtr,
    borrows_mut lp_pi: RawPtr
  ) -> Int32 as "CreateProcessA"
  def terminate_process(borrows h_proc: RawPtr, u_exit_code: UInt32) -> Int32 as "TerminateProcess"
end

extern_spec("user32", link: "user32", allocator: :none, cc: :system)
  def def_window_proc_a(borrows hwnd: RawPtr, msg: UInt32, wp: RawPtr, lp: RawPtr) -> RawPtr as "DefWindowProcA"
  def register_class_ex_a(borrows lpwcx: RawPtr) -> UInt16 as "RegisterClassExA"
  def create_window_ex_a(
    ex_style: UInt32,
    borrows cls_name: RawPtr,
    borrows wnd_name: RawPtr,
    style: UInt32,
    x: Int32,
    y: Int32,
    w: Int32,
    h: Int32,
    borrows parent: RawPtr,
    borrows menu: RawPtr,
    borrows hinst: RawPtr,
    borrows param: RawPtr
  ) -> RawPtr as "CreateWindowExA"
  def destroy_window(borrows hwnd: RawPtr) -> Int32 as "DestroyWindow"
  def get_dc(borrows hwnd: RawPtr) -> RawPtr as "GetDC"
  def release_dc(borrows hwnd: RawPtr, borrows hdc: RawPtr) -> Int32 as "ReleaseDC"
end

pub const STD_OUTPUT_HANDLE: UInt32 = 0xFFFF_FFF5_u32  # (DWORD)-11
pub const WS_OVERLAPPEDWINDOW: UInt32 = 0x00CF_0000_u32
pub const CS_OWNDC: UInt32 = 0x0000_0020_u32

# ============================================================================
# 2. Width-Safe Pointer, COM Vtable & C-String Helpers (x64 = 8B / x86 = 4B)
# ============================================================================

pub def arch_str -> StrView
  if Mem.size_of[RawPtr]() == 8_u64 then "x64" else "x86" end
end

pub trusted def read_ptr_at(src: RawPtr) -> RawPtr
  return Ffi.null if Ffi.null?(src)
  if Mem.size_of[RawPtr]() == 4_u64
    bits32 = Mem.volatile_read_u32(src)
    Ffi.ptr_add(Ffi.null, bits32.to_i64)
  else
    bits64 = Mem.volatile_read_u64(src)
    Ffi.ptr_add(Ffi.null, bits64.to_i64)
  end
end

pub trusted def write_ptr_at!(dst: RawPtr, val: RawPtr)
  return if Ffi.null?(dst)
  mut tmp: RawPtr = val
  if Mem.size_of[RawPtr]() == 4_u64
    Mem.volatile_write_u32(dst, Mem.volatile_read_u32(Mem.addr_of(tmp)))
  else
    Mem.volatile_write_u64(dst, Mem.volatile_read_u64(Mem.addr_of(tmp)))
  end
end

pub trusted def com_vtable_fn(obj: RawPtr, slot_idx: Int64) -> RawPtr
  return Ffi.null if Ffi.null?(obj)
  vtbl = read_ptr_at(obj)
  return Ffi.null if Ffi.null?(vtbl)
  ps = Mem.size_of[RawPtr]().to_i64
  read_ptr_at(Ffi.ptr_add(vtbl, slot_idx * ps))
end

pub trusted def com_release(obj: RawPtr)
  return if Ffi.null?(obj)
  pfn = com_vtable_fn(obj, 2)
  if !Ffi.null?(pfn)
    _ = Ffi.call_system[UInt32](pfn, obj)
  end
end

pub trusted def zero_mem!(dst: RawPtr, nbytes: Int64)
  return if Ffi.null?(dst)
  mut i: Int64 = 0
  while i < nbytes
    Mem.volatile_write_u8(Ffi.ptr_add(dst, i), 0_u8)
    i += 1
  end
end

pub trusted def copy_sv_cstr!(dst: RawPtr, cap: Int64, s: StrView)
  return if Ffi.null?(dst) || cap <= 0
  mut i: Int64 = 0
  while i < s.len && i + 1 < cap
    Mem.volatile_write_u8(Ffi.ptr_add(dst, i), s.byte_at(i))
    i += 1
  end
  Mem.volatile_write_u8(Ffi.ptr_add(dst, i), 0_u8)
end

pub trusted def cstr_len(p: RawPtr, max_len: Int64) -> UInt32
  return 0_u32 if Ffi.null?(p)
  mut i: Int64 = 0
  while i < max_len
    break if Mem.volatile_read_u8(Ffi.ptr_add(p, i)) == 0_u8
    i += 1
  end
  i.to_u32
end

pub trusted def cstr_contains_substr?(hay: RawPtr, needle: StrView) -> Bool
  return false if Ffi.null?(hay) || needle.len == 0
  mut i: Int64 = 0
  while i < 1024
    ch = Mem.volatile_read_u8(Ffi.ptr_add(hay, i))
    break if ch == 0_u8
    mut j: Int64 = 0
    mut matched = true
    while j < needle.len
      hb = Mem.volatile_read_u8(Ffi.ptr_add(hay, i + j))
      if hb != needle.byte_at(j)
        matched = false
        break
      end
      j += 1
    end
    return true if matched
    i += 1
  end
  false
end

# ============================================================================
# 3. Freestanding Console Output & Hidden Win32 Window Creation
# ============================================================================

pub trusted def append_json_cstr(jb: val.JsonBuf, cstr: RawPtr) -> val.JsonBuf
  mut out = jb
  out.push_byte!(34_u8)
  if !Ffi.null?(cstr)
    mut i: Int64 = 0
    while i < 64 && out.len + 2_u64 < val.JSON_BUF_CAP
      b = Mem.volatile_read_u8(Ffi.ptr_add(cstr, i))
      break if b == 0_u8
      if b == 34_u8 || b == 92_u8
        out.push_byte!(92_u8)
        out.push_byte!(b)
      elsif b >= 32_u8 && b < 127_u8
        out.push_byte!(b)
      end
      i += 1
    end
  end
  out.push_byte!(34_u8)
  out
end

pub trusted def write_json_stdout_ptr(buf_ptr: RawPtr, len: UInt32)
  h_out = kernel32.get_std_handle(STD_OUTPUT_HANDLE)
  return if Ffi.null?(h_out) || Ffi.null?(buf_ptr)
  mut written: UInt32 = 0_u32
  _ = kernel32.write_file(h_out, buf_ptr, len, Mem.addr_of(written), Ffi.null)
end

#[extern_c(no_unwind, system)]
pub trusted def guest_wnd_proc(hwnd: RawPtr, msg: UInt32, wp: RawPtr, lp: RawPtr) -> RawPtr
  user32.def_window_proc_a(hwnd, msg, wp, lp)
end

pub trusted def create_hidden_window(cls: StrView, width: Int32, height: Int32) -> RawPtr
  hinst = kernel32.get_module_handle_a(Ffi.null)
  mut cls_buf: FixedArray[UInt8, 64] = FixedArray.filled(0_u8)
  copy_sv_cstr!(Mem.addr_of(cls_buf), 64, cls)

  mut wc = wabi.WinWndClassExA.new(
    cb_size: Mem.size_of[wabi.WinWndClassExA]().to_u32,
    style: CS_OWNDC,
    lpfn_wnd_proc: Ffi.fn_addr(guest_wnd_proc),
    cb_cls_extra: 0_i32,
    cb_wnd_extra: 0_i32,
    h_instance: hinst,
    h_icon: Ffi.null,
    h_cursor: Ffi.null,
    hbr_background: Ffi.null,
    lpsz_menu_name: Ffi.null,
    lpsz_class_name: Mem.addr_of(cls_buf),
    h_icon_sm: Ffi.null
  )
  _ = user32.register_class_ex_a(Mem.addr_of(wc))
  user32.create_window_ex_a(
    0_u32,
    Mem.addr_of(cls_buf),
    Mem.addr_of(cls_buf),
    WS_OVERLAPPEDWINDOW,
    0_i32,
    0_i32,
    width,
    height,
    Ffi.null,
    Ffi.null,
    hinst,
    Ffi.null
  )
end

pub trusted def exit_with_json(pass: Bool, buf_ptr: RawPtr, len: UInt32)
  write_json_stdout_ptr(buf_ptr, len)
  mut nl: UInt8 = 10_u8
  write_json_stdout_ptr(Mem.addr_of(nl), 1_u32)
  kernel32.exit_process(if pass then 0_u32 else 1_u32 end)
end

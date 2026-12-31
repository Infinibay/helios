# Helios UMD11 — Freestanding Windows 11 D3D11.1 + DXGI 1.5 DLL Entrypoint (x64 & x86 WoW64)
# Owns:    Loader-lock-safe DllMain, OpenAdapter10_2, OpenAdapter (E_FAIL), Win32 HeapAlloc hooks,
#          and ntdll.dll-only HKLM\...\Helios\UmdAllowList registry check (ZERO advapi32/CRT!)
# Flow:    d3d11.dll / u_dxgi.dll -> OpenAdapter10_2 -> ddi_adapter -> ddi_device_* / ddi_dxgi
# Safety:  freestanding; strict PE imports kernel32.dll + ntdll.dll ONLY (verify-windows-pe.py --kind umd-d3d)

module HeliosUmd11Win32Dll
freestanding

import ddi_abi as u_ddi
import hcmd_bridge as u_hcmd
import state_machine as u_sm
import ddi_adapter as u_adp
import ddi_device_t1_t2 as u_t12
import ddi_dxgi as u_dxgi
import helios_client_core.win_heap as cc_heap

# ============================================================================
# 1. Strict PE Import Allowlist: kernel32.dll + ntdll.dll ONLY (Zero CRT/advapi32!)
# ============================================================================

extern_spec("kernel32", cc: :system)
  def disable_thread_library_calls(h_mod: RawPtr) -> Int32 as "DisableThreadLibraryCalls"
  def get_module_file_name_a(h_mod: RawPtr, buf: RawPtr, size: UInt32) -> UInt32 as "GetModuleFileNameA"
  def exit_process(code: UInt32) as "ExitProcess"
end

extern_spec("ntdll", cc: :system)
  def nt_open_key(p_key_handle: RawPtr, desired_access: UInt32, p_obj_attr: RawPtr) -> Int32 as "NtOpenKey"
  def nt_query_value_key(
    key_handle: RawPtr, p_val_name: RawPtr, info_class: UInt32,
    p_info: RawPtr, length: UInt32, p_result_len: RawPtr
  ) -> Int32 as "NtQueryValueKey"
  def nt_close(handle: RawPtr) -> Int32 as "NtClose"
end

const HEAP_ZERO_MEMORY: UInt32 = 0x0000_0008_u32
const KEY_QUERY_VALUE: UInt32 = 0x0000_0001_u32
const OBJ_CASE_INSENSITIVE: UInt32 = 0x0000_0040_u32
const KEY_VALUE_PARTIAL_INFO_CLASS: UInt32 = 2_u32

#[repr(C)]
struct UnicodeStringC
  length: UInt16
  maximum_length: UInt16
  buffer: RawPtr
end

#[repr(C)]
struct ObjectAttributesC
  length: UInt32
  root_directory: RawPtr
  object_name: RawPtr
  attributes: UInt32
  security_descriptor: RawPtr
  security_quality_of_service: RawPtr
end

# ============================================================================
# 2. Freestanding Panic Handler & Adapter Free Hook (HeapAlloc via helios-client-core!)
# ============================================================================

#[panic_handler]
def win32_umd_panic(msg: StrView, file: StrView, line: Int32) -> Never
  _ = msg; _ = file; _ = line
  trusted(reason: "terminate process cleanly on unrecoverable UMD panic") do
    kernel32.exit_process(0xC000_0409_u32)
  end
  while true
  end
end

#[extern_c(no_unwind, system)]
trusted def win32_free_adapter_hook(ptr: RawPtr)
  cc_heap.win_heap_free(ptr, Mem.size_of[u_sm.Umd11Adapter](), 8_u64)
end

# Pure-Demantoid freestanding StrView slice helper (aliased to `dm_rt_str_slice` at link time;
# NOT listed in `helios_umd11.def`, so it never appears in the DLL export table).
#[export("helios_dm_rt_str_slice")]
trusted def helios_dm_rt_str_slice(out_sv: RawPtr, src_sv: RawPtr, start_idx: USize, end_idx: USize)
  return if Ffi.null?(out_sv) || Ffi.null?(src_sv)
  ptr_sz = Mem.size_of[RawPtr]()
  base = u_hcmd.read_ptr_at(src_sv, 0_u64)
  len_u64 = if ptr_sz == 4_u64 then u_hcmd.read_u32_at(src_sv, 4_u64).to_u64 else u_hcmd.read_u64_at(src_sv, 8_u64) end
  s0 = start_idx.to_u64
  e0 = end_idx.to_u64
  s = if s0 <= len_u64 then s0 else len_u64 end
  e1 = if e0 <= len_u64 then e0 else len_u64 end
  e = if e1 >= s then e1 else s end
  out_len = e - s
  u_hcmd.write_ptr_at!(out_sv, 0_u64, Ffi.ptr_add(base, s))
  if ptr_sz == 4_u64
    u_hcmd.write_u32_at!(out_sv, 4_u64, out_len.to_u32)
  else
    u_hcmd.write_u64_at!(out_sv, 8_u64, out_len)
  end
end

# Pure-Demantoid 64-bit unsigned division/modulo helpers for freestanding i686 (-nostdlib, ZERO libgcc!).
# Aliased to `___udivdi3` / `___umoddi3` on x86 link only; never exported in `helios_umd11.def`.
#[export("helios_udivdi3")]
def helios_udivdi3(n: UInt64, d: UInt64) -> UInt64
  return 0_u64 if d == 0_u64
  mut q: UInt64 = 0_u64
  mut r: UInt64 = 0_u64
  mut bit: Int32 = 63_i32
  while bit >= 0_i32
    sh = bit.to_u64
    r = (r << 1_u64) | ((n >> sh) & 1_u64)
    if r >= d
      r -= d
      q = q | (1_u64 << sh)
    end
    bit -= 1_i32
  end
  q
end

#[export("helios_umoddi3")]
def helios_umoddi3(n: UInt64, d: UInt64) -> UInt64
  return 0_u64 if d == 0_u64
  mut r: UInt64 = 0_u64
  mut bit: Int32 = 63_i32
  while bit >= 0_i32
    sh = bit.to_u64
    r = (r << 1_u64) | ((n >> sh) & 1_u64)
    if r >= d
      r -= d
    end
    bit -= 1_i32
  end
  r
end

# ============================================================================
# 3. Optional Registry UmdAllowList Check via ntdll.dll (M3->M4 Safe DWM Cutover)
# ============================================================================
# Reads \Registry\Machine\SOFTWARE\Infinibay\Helios\UmdAllowList via NtOpenKey/NtQueryValueKey
# (strictly ntdll.dll, ZERO advapi32.dll!). If absent/empty -> permits all processes (M4+ mode).

def write_ascii_to_utf16!(mut dst: FixedArray[UInt16, 64], s: StrView) -> UInt16
  mut i: UInt64 = 0_u64
  n = if s.size < 63_u64 then s.size else 63_u64 end
  while i < n
    dst[i] = s.byte_at(i).to_u16
    i += 1_u64
  end
  dst[n] = 0_u16
  (n * 2_u64).to_u16
end

def check_umd_allowlist_for_current_process? -> Bool
  mut key_w: FixedArray[UInt16, 64] = FixedArray.filled(0_u16)
  mut val_w: FixedArray[UInt16, 64] = FixedArray.filled(0_u16)
  key_bytes = write_ascii_to_utf16!(mut key_w, "\\Registry\\Machine\\SOFTWARE\\Infinibay\\Helios")
  val_bytes = write_ascii_to_utf16!(mut val_w, "UmdAllowList")

  mut key_handle = Ffi.null
  mut info_buf: FixedArray[UInt8, 512] = FixedArray.filled(0_u8)
  mut res_len: UInt32 = 0_u32
  mut proc_buf: FixedArray[UInt8, 260] = FixedArray.filled(0_u8)

  trusted(reason: "query HKLM\\SOFTWARE\\Infinibay\\Helios\\UmdAllowList via ntdll.dll without advapi32.dll") do
    mut key_us = UnicodeStringC.new(
      length: key_bytes,
      maximum_length: key_bytes + 2_u16,
      buffer: Mem.addr_of(key_w)
    )
    mut oa = ObjectAttributesC.new(
      length: Mem.size_of[ObjectAttributesC]().to_u32,
      root_directory: Ffi.null,
      object_name: Mem.addr_of(key_us),
      attributes: OBJ_CASE_INSENSITIVE,
      security_descriptor: Ffi.null,
      security_quality_of_service: Ffi.null
    )
    st = ntdll.nt_open_key(Mem.addr_of(key_handle), KEY_QUERY_VALUE, Mem.addr_of(oa))
    return true if st != u_ddi.STATUS_SUCCESS || Ffi.null?(key_handle)

    mut val_us = UnicodeStringC.new(
      length: val_bytes,
      maximum_length: val_bytes + 2_u16,
      buffer: Mem.addr_of(val_w)
    )
    qst = ntdll.nt_query_value_key(
      key_handle,
      Mem.addr_of(val_us),
      KEY_VALUE_PARTIAL_INFO_CLASS,
      Mem.addr_of(info_buf),
      512_u32,
      Mem.addr_of(res_len)
    )
    _ = ntdll.nt_close(key_handle)
    return true if qst != u_ddi.STATUS_SUCCESS || res_len <= 12_u32

    # KEY_VALUE_PARTIAL_INFORMATION: u32 TitleIndex (0), u32 Type (4), u32 DataLength (8), u8 Data[12..]
    val_type = Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(info_buf), 4_u64))
    data_len = Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(info_buf), 8_u64))
    return true if data_len < 2_u32

    # Convert UTF-16LE REG_SZ (Type=1) or REG_MULTI_SZ (Type=7) into ';'-delimited ASCII for umd_allowlist_permits_raw?
    mut ascii_allow: FixedArray[UInt8, 256] = FixedArray.filled(0_u8)
    mut a_len: UInt64 = 0_u64
    mut off: UInt64 = 12_u64
    mut prev_nul = false
    max_off = if (12_u64 + data_len.to_u64) <= 512_u64 then 12_u64 + data_len.to_u64 else 512_u64 end
    while off + 1_u64 < max_off && a_len < 255_u64
      lo = info_buf[off]
      hi = info_buf[off + 1_u64]
      if lo == 0_u8 && hi == 0_u8
        break if val_type != 7_u32 || prev_nul
        prev_nul = true
        if a_len > 0_u64
          ascii_allow[a_len] = 59_u8  # ';'
          a_len += 1_u64
        end
      else
        prev_nul = false
        ascii_allow[a_len] = lo
        a_len += 1_u64
      end
      off += 2_u64
    end
    return true if a_len == 0_u64

    plen = kernel32.get_module_file_name_a(Ffi.null, Mem.addr_of(proc_buf), 260_u32)
    return false if plen == 0_u32

    u_sm.umd_allowlist_permits_raw?(Mem.addr_of(ascii_allow), a_len, Mem.addr_of(proc_buf), plen.to_u64)
  end
end

# ============================================================================
# 4. Exported DLL Entrypoints (Loader-Lock-Safe DllMain, OpenAdapter10_2, OpenAdapter)
# ============================================================================

# Strictly loader-lock-safe DllMain: DisableThreadLibraryCalls ONLY! Zero IPC, locks, or threads.
#[export("DllMain", cc: "system")]
pub trusted def dll_main(hinst_dll: RawPtr, fdw_reason: UInt32, lp_reserved: RawPtr) -> Int32
  _ = lp_reserved
  if fdw_reason == u_ddi.DLL_PROCESS_ATTACH
    trusted(reason: "disable thread attach/detach notifications under Windows loader lock") do
      _ = kernel32.disable_thread_library_calls(hinst_dll)
    end
  end
  1_i32
end

# Primary D3D10.2 / D3D11.1 + DXGI 1.5 WDDM UMD entry point.
#[export("OpenAdapter10_2", cc: "system")]
pub trusted def open_adapter_10_2(p_open_data: RawPtr) -> Int32
  return u_ddi.E_INVALIDARG if Ffi.null?(p_open_data)
  # Optional M3->M4 DWM cutover allowlist check (returns E_FAIL for non-allowlisted processes so DWM stays on WARP)
  if !check_umd_allowlist_for_current_process?
    return u_ddi.E_FAIL
  end

  h_rt_adp = u_hcmd.read_ptr_at(p_open_data, Mem.offset_of[u_ddi.D3d10DdiArgOpenAdapter, :hRTAdapter]())
  iface = u_hcmd.read_u32_at(p_open_data, Mem.offset_of[u_ddi.D3d10DdiArgOpenAdapter, :Interface]())
  ver = u_hcmd.read_u32_at(p_open_data, Mem.offset_of[u_ddi.D3d10DdiArgOpenAdapter, :Version]())
  p_adp_cb = u_hcmd.read_ptr_at(p_open_data, Mem.offset_of[u_ddi.D3d10DdiArgOpenAdapter, :pAdapterCallbacks]())
  p_adp_f2 = u_hcmd.read_ptr_at(p_open_data, Mem.offset_of[u_ddi.D3d10DdiArgOpenAdapter, :pAdapterFuncs_2]())
  return u_ddi.E_INVALIDARG if Ffi.null?(p_adp_f2)

  # Wire table populator hooks before returning adapter callbacks
  u_adp.register_adapter_hooks!(
    Ffi.fn_addr(u_t12.fill_d3d11_1_device_funcs!),
    Ffi.fn_addr(u_dxgi.fill_dxgi1_5_base_funcs!),
    Ffi.fn_addr(win32_free_adapter_hook)
  )

  adapter_mem = cc_heap.win_heap_alloc_zeroed(Mem.size_of[u_sm.Umd11Adapter](), 8_u64)
  return u_ddi.E_OUTOFMEMORY if Ffi.null?(adapter_mem)

  mut adp_obj = u_sm.Umd11Adapter.new(
    magic: u_sm.UMD11_ADAPTER_MAGIC,
    iface_version: iface,
    build_version: ver,
    flags: 0_u32,
    h_rt_adapter: h_rt_adp,
    p_adapter_callbacks: p_adp_cb,
    shm_total_size: 268435456_u64,
    next_context_id: 1_u32,
    active_devices: 0_u32
  )
  u_hcmd.mem_copy!(adapter_mem, Mem.addr_of(adp_obj), Mem.size_of[u_sm.Umd11Adapter]())
  u_hcmd.write_ptr_at!(p_open_data, Mem.offset_of[u_ddi.D3d10DdiArgOpenAdapter, :hAdapter](), adapter_mem)

  u_adp.populate_adapter_funcs!(p_adp_f2)
  u_ddi.S_OK
end

# Minimal D3D9 OpenAdapter returning E_FAIL so D3D9 falls back cleanly (DEFER-09 / RFC-0003 §1.2).
#[export("OpenAdapter", cc: "system")]
pub trusted def open_adapter_d3d9(p_open_data: RawPtr) -> Int32
  _ = p_open_data
  u_ddi.E_FAIL
end

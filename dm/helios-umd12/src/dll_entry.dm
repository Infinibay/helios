# Helios D3D12 UMD — Freestanding Win64/Win32 DLL Entry & DDI Function Tables
# Owns:    Loader-lock-safe DllMain, OpenAdapter12, D3D12DDI_ADAPTERFUNCS, CORE_DEVICE,
#          COMMAND_LIST_{3D,COMPUTE,COPY}, COMMAND_QUEUE_CORE, DXGI1_6_1_DDI_BASE_FUNCTIONS.
# Imports: STRICTLY kernel32.dll + ntdll.dll ONLY (0 CRT, 0 DME runtime, 0 RWX).

module HeliosUmd12DllEntry
freestanding

import abi_types as abi
import caps_formats as caps
import adapter as adp
import device_funcs as devf
import cmd_list as cl
import sync_dxgi as sdx

# ============================================================================
# 1. Strict Win32 Imports (kernel32.dll & ntdll.dll ONLY, cc: :system)
# ============================================================================

extern_spec("kernel32", link: "kernel32", allocator: :none, cc: :system)
  def disable_thread_library_calls(borrows hinst: RawPtr) -> Int32 as "DisableThreadLibraryCalls"
  def get_process_heap -> RawPtr as "GetProcessHeap"
  def heap_alloc(borrows heap: RawPtr, flags: UInt32, bytes: RawPtr) -> returns_owned RawPtr as "HeapAlloc"
  def heap_free(borrows heap: RawPtr, flags: UInt32, consumes mem: RawPtr) -> Int32 as "HeapFree"
  def query_perf_counter(borrows_mut out_cnt: RawPtr) -> Int32 as "QueryPerformanceCounter"
  def set_event(borrows h_event: RawPtr) -> Int32 as "SetEvent"
end

extern_spec("ntdll", link: "ntdll", allocator: :none, cc: :system)
  def nt_yield_execution -> Int32 as "NtYieldExecution"
end

# Static negotiated state for freestanding zero-CRT operation (0 DME heap allocations)
static mut G_ADAPTER_VER: UInt64 = 0x000C_0000_0000_0054_u64
static mut G_ACTIVE_DEVICES: UInt32 = 0_u32
static mut G_NEXT_HANDLE_ID: UInt32 = 1_u32
static mut G_TIMELINE_VAL: UInt64 = 0_u64
static mut G_PRESENT_COUNT: UInt64 = 0_u64

#[panic_handler]
def umd12_panic(_msg: StrView, _file: StrView, _line: Int32) -> Never
  while true
    _ = trusted(reason: "freestanding panic yield via ntdll") do
      ntdll.nt_yield_execution()
    end
  end
end

# ============================================================================
# 2. Width-Safe Pointer & Slot Helpers (x64 = 8B / x86 = 4B)
# ============================================================================

def write_ptr_at(dst: RawPtr, val: RawPtr)
  return if Ffi.null?(dst)
  v = val
  if Mem.size_of[RawPtr]() == 4_u64
    bits32 = Mem.volatile_read_u32(Mem.addr_of(v))
    Mem.volatile_write_u32(dst, bits32)
  else
    bits64 = Mem.volatile_read_u64(Mem.addr_of(v))
    Mem.volatile_write_u64(dst, bits64)
  end
end

def read_ptr_at(src: RawPtr) -> RawPtr
  return Ffi.null if Ffi.null?(src)
  if Mem.size_of[RawPtr]() == 4_u64
    bits32 = Mem.volatile_read_u32(src)
    Ffi.ptr_add(Ffi.null, bits32.to_i64)
  else
    bits64 = Mem.volatile_read_u64(src)
    Ffi.ptr_add(Ffi.null, bits64.to_i64)
  end
end

def write_table_slot(table: RawPtr, slot_idx: Int64, fn_ptr: RawPtr)
  ps = Mem.size_of[RawPtr]().to_i64
  write_ptr_at(Ffi.ptr_add(table, slot_idx * ps), fn_ptr)
end

def alloc_win_zeroed(bytes: Int64) -> RawPtr
  trusted(reason: "Win32 ProcessHeap HEAP_ZERO_MEMORY allocation with pointer-sized SIZE_T") do
    heap = kernel32.get_process_heap()
    return Ffi.null if Ffi.null?(heap)
    kernel32.heap_alloc(heap, 8_u32, Ffi.ptr_add(Ffi.null, bytes))
  end
end

def free_win_mem(mem: RawPtr)
  return if Ffi.null?(mem)
  _ = trusted(reason: "Win32 ProcessHeap HeapFree on previously allocated private block") do
    heap = kernel32.get_process_heap()
    if !Ffi.null?(heap)
      kernel32.heap_free(heap, 0_u32, mem)
    else
      0_i32
    end
  end
end

# ============================================================================
# 3. Core D3D12 Device Callbacks (incl. 16B & 20B sret ABI Value Returns!)
# ============================================================================

# Returns 16B D3D12DDI_RESOURCE_ALLOCATION_INFO -> automatic ptr sret(...) on x64 & x86!
#[extern_c(no_unwind, system)]
def umd12_get_resource_allocation_info(
  _hdev: RawPtr,
  num_descs: UInt32,
  _p_descs: RawPtr
) -> abi.D3D12DDI_RESOURCE_ALLOCATION_INFO
  if num_descs == 0_u32
    return abi.D3D12DDI_RESOURCE_ALLOCATION_INFO.new(size_in_bytes: 65536_u64, alignment: 65536_u64)
  end
  caps.compute_resource_allocation_info(256_u64, 256_u64, 1_u64, 28_u32, 1_u32)
end

# Returns 20B D3D12DDI_HEAP_PROPERTIES -> automatic ptr sret(...) on x64 & x86!
#[extern_c(no_unwind, system)]
def umd12_get_custom_heap_properties(
  _hdev: RawPtr,
  node_mask: UInt32,
  heap_type: UInt32
) -> abi.D3D12DDI_HEAP_PROPERTIES
  devf.compute_custom_heap_properties(node_mask, heap_type)
end

#[extern_c(no_unwind, system)]
def umd12_dev_calc_private_size(_hdev: RawPtr, _p_arg: RawPtr) -> RawPtr
  Ffi.ptr_add(Ffi.null, 256)
end

#[extern_c(no_unwind, system)]
def umd12_dev_create_ok(_hdev: RawPtr, _p_arg: RawPtr, h_obj: RawPtr, _h_rt: RawPtr) -> Int32
  if !Ffi.null?(h_obj)
    id = trusted(reason: "allocate monotonic freestanding UMD object handle ID") do
      cur = G_NEXT_HANDLE_ID
      G_NEXT_HANDLE_ID = cur + 1_u32
      cur
    end
    Mem.volatile_write_u32(h_obj, id)
  end
  abi.S_OK
end

#[extern_c(no_unwind, system)]
def umd12_dev_destroy_noop(_hdev: RawPtr, _h_obj: RawPtr)
  ()
end

#[extern_c(no_unwind, system)]
def umd12_dev_check_format_support(_hdev: RawPtr, dxgi_fmt: UInt32, p_sup1: RawPtr, p_sup2: RawPtr)
  if !Ffi.null?(p_sup1)
    Mem.volatile_write_u32(p_sup1, caps.dxgi_format_support_flags(dxgi_fmt))
  end
  if !Ffi.null?(p_sup2)
    Mem.volatile_write_u32(p_sup2, 0_u32)
  end
end

#[extern_c(no_unwind, system)]
def umd12_dev_get_copyable_footprints(
  _hdev: RawPtr,
  width: UInt32,
  height: UInt32,
  dxgi_fmt: UInt32,
  p_out_pitch: RawPtr,
  p_out_total: RawPtr
)
  w = if width == 0_u32 then 1_u64 elsif width > 16384_u32 then 16384_u64 else width.to_u64 end
  h = if height == 0_u32 then 1_u64 elsif height > 16384_u32 then 16384_u64 else height.to_u64 end
  fp = caps.compute_copyable_footprint(0_u64, w, h, 1_u64, dxgi_fmt)
  if !Ffi.null?(p_out_pitch)
    Mem.volatile_write_u32(p_out_pitch, fp.row_pitch.to_u32)
  end
  if !Ffi.null?(p_out_total)
    Mem.volatile_write_u64(p_out_total, fp.total_bytes)
  end
end

#[extern_c(no_unwind, system)]
def umd12_dev_copy_descriptors_simple(
  _hdev: RawPtr,
  num_descs: UInt32,
  _dst_start: RawPtr,
  _src_start: RawPtr,
  heap_type: UInt32
)
  _ = num_descs
  _ = heap_type
  ()
end

#[extern_c(no_unwind, system)]
def umd12_dev_get_desc_handle_inc_size(_hdev: RawPtr, _heap_type: UInt32) -> UInt32
  32_u32
end

#[extern_c(no_unwind, system)]
def umd12_dev_fence_get_completed_value(_hdev: RawPtr, _h_fence: RawPtr) -> UInt64
  trusted(reason: "O(1) read of monitored fence timeline counter") do
    G_TIMELINE_VAL
  end
end

#[extern_c(no_unwind, system)]
def umd12_dev_fence_set_event(_hdev: RawPtr, _h_fence: RawPtr, target_val: UInt64, h_event: RawPtr) -> Int32
  cur = trusted(reason: "read monitored fence timeline counter") do
    G_TIMELINE_VAL
  end
  if cur >= target_val && !Ffi.null?(h_event)
    _ = trusted(reason: "signal Win32 event when monitored fence value already reached") do
      kernel32.set_event(h_event)
    end
  end
  abi.S_OK
end

#[extern_c(no_unwind, system)]
def umd12_dev_open_shared_resource(_hdev: RawPtr, p_priv: RawPtr, p_out_id: RawPtr) -> Int32
  return abi.E_INVALIDARG if Ffi.null?(p_priv)
  magic = Mem.volatile_read_u32(p_priv)
  ver = Mem.volatile_read_u32(Ffi.ptr_add(p_priv, 4))
  gsid = Mem.volatile_read_u64(Ffi.ptr_add(p_priv, 8))
  return abi.E_INVALIDARG if magic != abi.HELIOS_UMD_PRIVATE_DATA_MAGIC || ver != abi.HELIOS_UMD_PRIVATE_DATA_VERSION || gsid == 0_u64
  if !Ffi.null?(p_out_id)
    Mem.volatile_write_u64(p_out_id, gsid)
  end
  abi.S_OK
end

# ============================================================================
# 4. Command List (3D/Compute/Copy), Queue & Separate DXGI 1.6.1 Callbacks
# ============================================================================

#[extern_c(no_unwind, system)]
def umd12_cmd_void_1(_hcl: RawPtr)
  ()
end

#[extern_c(no_unwind, system)]
def umd12_cmd_void_2(_hcl: RawPtr, _a0: RawPtr)
  ()
end

#[extern_c(no_unwind, system)]
def umd12_cmd_void_4(_hcl: RawPtr, _a0: UInt32, _a1: UInt32, _a2: UInt32)
  ()
end

#[extern_c(no_unwind, system)]
def umd12_cmd_close(_hcl: RawPtr) -> Int32
  abi.S_OK
end

#[extern_c(no_unwind, system)]
def umd12_cmd_reset(_hcl: RawPtr, _h_alloc: RawPtr, _h_pso: RawPtr) -> Int32
  abi.S_OK
end

#[extern_c(no_unwind, system)]
def umd12_cmd_resource_barrier(_hcl: RawPtr, _num_barriers: UInt32, _p_barriers: RawPtr)
  ()
end

#[extern_c(no_unwind, system)]
def umd12_queue_execute_command_lists(_hq: RawPtr, num_lists: UInt32, _p_lists: RawPtr)
  if num_lists > 0_u32
    trusted(reason: "advance queue timeline milestone on ExecuteCommandLists") do
      G_TIMELINE_VAL = G_TIMELINE_VAL + 1_u64
    end
  end
end

#[extern_c(no_unwind, system)]
def umd12_queue_signal(_hq: RawPtr, _h_fence: RawPtr, val: UInt64) -> Int32
  trusted(reason: "monotonic queue fence signal update") do
    if val > G_TIMELINE_VAL
      G_TIMELINE_VAL = val
    end
  end
  abi.S_OK
end

#[extern_c(no_unwind, system)]
def umd12_queue_get_timestamp_freq(_hq: RawPtr, p_freq: RawPtr) -> Int32
  return abi.E_INVALIDARG if Ffi.null?(p_freq)
  Mem.volatile_write_u64(p_freq, cl.HELIOS_TIMESTAMP_FREQ_HZ)
  abi.S_OK
end

#[extern_c(no_unwind, system)]
def umd12_queue_get_clock_calibration(_hq: RawPtr, p_gpu_ts: RawPtr, p_cpu_ts: RawPtr) -> Int32
  return abi.E_INVALIDARG if Ffi.null?(p_gpu_ts) || Ffi.null?(p_cpu_ts)
  cpu_qpc: UInt64 = 0_u64
  _ = trusted(reason: "read Win32 QueryPerformanceCounter into stack UInt64") do
    kernel32.query_perf_counter(Mem.addr_of(cpu_qpc))
  end
  Mem.volatile_write_u64(p_cpu_ts, cpu_qpc)
  Mem.volatile_write_u64(p_gpu_ts, cpu_qpc)
  abi.S_OK
end

# Separate DXGI 1.6.1 DDI callbacks (NEVER emit OP_WSI_PRESENT; KMD owns HPRS!)
#[extern_c(no_unwind, system)]
def umd12_dxgi_present1(_p_args: RawPtr) -> Int32
  trusted(reason: "update WDDM DXGI 1.6.1 present and timeline counters") do
    G_PRESENT_COUNT = G_PRESENT_COUNT + 1_u64
    G_TIMELINE_VAL = G_TIMELINE_VAL + 1_u64
  end
  abi.S_OK
end

#[extern_c(no_unwind, system)]
def umd12_dxgi_blt(_p_args: RawPtr) -> Int32
  abi.S_OK
end

#[extern_c(no_unwind, system)]
def umd12_dxgi_rotate_identities(_p_args: RawPtr) -> Int32
  abi.S_OK
end

#[extern_c(no_unwind, system)]
def umd12_dxgi_resolve_shared(_p_args: RawPtr) -> Int32
  abi.S_OK
end

#[extern_c(no_unwind, system)]
def umd12_dxgi_offer_reclaim(_p_args: RawPtr) -> Int32
  abi.S_OK
end

#[extern_c(no_unwind, system)]
def umd12_dxgi_trim_residency(_p_args: RawPtr) -> Int32
  abi.S_OK
end

# ============================================================================
# 5. DDI Table Fillers (Strict TableSize Guard BEFORE Any Write!)
# ============================================================================

def fill_device_core_table(p_table: RawPtr, slots: UInt64)
  i: Int64 = 0
  while i < slots.to_i64
    write_table_slot(p_table, i, Ffi.fn_addr(umd12_dev_create_ok))
    i += 1
  end
  write_table_slot(p_table, 0, Ffi.fn_addr(umd12_dev_calc_private_size))
  write_table_slot(p_table, 1, Ffi.fn_addr(umd12_dev_create_ok))
  write_table_slot(p_table, 2, Ffi.fn_addr(umd12_dev_destroy_noop))
  write_table_slot(p_table, 3, Ffi.fn_addr(umd12_dev_check_format_support))
  write_table_slot(p_table, 4, Ffi.fn_addr(umd12_get_resource_allocation_info))
  write_table_slot(p_table, 5, Ffi.fn_addr(umd12_get_custom_heap_properties))
  write_table_slot(p_table, 6, Ffi.fn_addr(umd12_dev_get_copyable_footprints))
  write_table_slot(p_table, 7, Ffi.fn_addr(umd12_dev_copy_descriptors_simple))
  write_table_slot(p_table, 8, Ffi.fn_addr(umd12_dev_get_desc_handle_inc_size))
  write_table_slot(p_table, 9, Ffi.fn_addr(umd12_dev_fence_get_completed_value))
  write_table_slot(p_table, 10, Ffi.fn_addr(umd12_dev_fence_set_event))
  write_table_slot(p_table, 11, Ffi.fn_addr(umd12_dev_open_shared_resource))
end

def fill_cmd_list_table(p_table: RawPtr, slots: UInt64)
  i: Int64 = 0
  while i < slots.to_i64
    write_table_slot(p_table, i, Ffi.fn_addr(umd12_cmd_void_2))
    i += 1
  end
  write_table_slot(p_table, 0, Ffi.fn_addr(umd12_cmd_close))
  write_table_slot(p_table, 1, Ffi.fn_addr(umd12_cmd_reset))
  write_table_slot(p_table, 2, Ffi.fn_addr(umd12_cmd_resource_barrier))
  write_table_slot(p_table, 3, Ffi.fn_addr(umd12_cmd_void_4))
  write_table_slot(p_table, 4, Ffi.fn_addr(umd12_cmd_void_1))
end

def fill_cmd_queue_table(p_table: RawPtr, slots: UInt64)
  i: Int64 = 0
  while i < slots.to_i64
    write_table_slot(p_table, i, Ffi.fn_addr(umd12_queue_signal))
    i += 1
  end
  write_table_slot(p_table, 0, Ffi.fn_addr(umd12_queue_execute_command_lists))
  write_table_slot(p_table, 1, Ffi.fn_addr(umd12_queue_signal))
  write_table_slot(p_table, 2, Ffi.fn_addr(umd12_queue_get_timestamp_freq))
  write_table_slot(p_table, 3, Ffi.fn_addr(umd12_queue_get_clock_calibration))
end

def fill_dxgi_161_table(p_table: RawPtr, slots: UInt64)
  i: Int64 = 0
  while i < slots.to_i64
    write_table_slot(p_table, i, Ffi.fn_addr(umd12_dxgi_present1))
    i += 1
  end
  write_table_slot(p_table, 0, Ffi.fn_addr(umd12_dxgi_present1))
  write_table_slot(p_table, 1, Ffi.fn_addr(umd12_dxgi_present1))
  write_table_slot(p_table, 2, Ffi.fn_addr(umd12_dxgi_present1))
  write_table_slot(p_table, 3, Ffi.fn_addr(umd12_dxgi_blt))
  write_table_slot(p_table, 4, Ffi.fn_addr(umd12_dxgi_rotate_identities))
  write_table_slot(p_table, 5, Ffi.fn_addr(umd12_dxgi_resolve_shared))
  write_table_slot(p_table, 6, Ffi.fn_addr(umd12_dxgi_offer_reclaim))
  write_table_slot(p_table, 7, Ffi.fn_addr(umd12_dxgi_offer_reclaim))
  write_table_slot(p_table, 8, Ffi.fn_addr(umd12_dxgi_trim_residency))
  write_table_slot(p_table, 9, Ffi.fn_addr(umd12_dxgi_present1))
end

# ============================================================================
# 6. D3D12DDI_ADAPTERFUNCS Callbacks (8 Slots)
# ============================================================================

#[extern_c(no_unwind, system)]
def umd12_calc_private_device_size(_hadapter: RawPtr, _p_args: RawPtr) -> RawPtr
  Ffi.ptr_add(Ffi.null, adp.PRIVATE_DEVICE_STATE_BYTES.to_i64)
end

#[extern_c(no_unwind, system)]
def umd12_create_device(_hadapter: RawPtr, p_create_args: RawPtr) -> Int32
  return abi.E_INVALIDARG if Ffi.null?(p_create_args)
  trusted(reason: "track active D3D12 device count") do
    G_ACTIVE_DEVICES = G_ACTIVE_DEVICES + 1_u32
  end
  abi.S_OK
end

#[extern_c(no_unwind, system)]
def umd12_close_adapter(hadapter: RawPtr) -> Int32
  free_win_mem(hadapter)
  abi.S_OK
end

#[extern_c(no_unwind, system)]
def umd12_get_supported_versions(_hadapter: RawPtr, p_count: RawPtr, p_versions: RawPtr) -> Int32
  return abi.E_INVALIDARG if Ffi.null?(p_count)
  if Ffi.null?(p_versions)
    Mem.volatile_write_u32(p_count, abi.D3D12DDI_SUPPORTED_VERSION_COUNT)
    return abi.S_OK
  end
  cap = Mem.volatile_read_u32(p_count)
  return abi.E_INVALIDARG if cap < abi.D3D12DDI_SUPPORTED_VERSION_COUNT
  i: UInt32 = 0_u32
  while i < abi.D3D12DDI_SUPPORTED_VERSION_COUNT
    ver = adp.adapter_supported_version_at(i)
    Mem.volatile_write_u64(Ffi.ptr_add(p_versions, i.to_i64 * 8), ver)
    i += 1_u32
  end
  Mem.volatile_write_u32(p_count, abi.D3D12DDI_SUPPORTED_VERSION_COUNT)
  abi.S_OK
end

#[extern_c(no_unwind, system)]
def umd12_get_caps(_hadapter: RawPtr, p_caps_arg: RawPtr) -> Int32
  return abi.E_INVALIDARG if Ffi.null?(p_caps_arg)
  cap_type = Mem.volatile_read_u32(p_caps_arg)
  p_data = read_ptr_at(Ffi.ptr_add(p_caps_arg, Mem.size_of[RawPtr]().to_i64))
  return abi.S_OK if Ffi.null?(p_data)
  snap = caps.default_d3d12_caps
  Mem.volatile_write_u32(p_data, caps.query_caps_word(snap, cap_type, 0_u32))
  abi.S_OK
end

#[extern_c(no_unwind, system)]
def umd12_get_optional_ddi_tables(_hadapter: RawPtr, p_count: RawPtr, _p_tables: RawPtr) -> Int32
  return abi.E_INVALIDARG if Ffi.null?(p_count)
  ver = trusted(reason: "read negotiated adapter DDI version") do
    G_ADAPTER_VER
  end
  Mem.volatile_write_u32(p_count, adp.adapter_get_optional_ddi_table_count(ver))
  abi.S_OK
end

# Strict TableSize validation BEFORE writing any slot!
#[extern_c(no_unwind, system)]
def umd12_fill_ddi_table(
  _hadapter: RawPtr,
  table_type: UInt32,
  p_table: RawPtr,
  table_size: RawPtr,
  ddi_version: UInt32,
  _h_rt_dev: RawPtr
) -> Int32
  return abi.E_INVALIDARG if Ffi.null?(p_table)
  ps = Mem.size_of[RawPtr]()
  return abi.E_INVALIDARG if ps != 4_u64 && ps != 8_u64
  # Extract supplied byte size width-safely from SIZE_T (passed as RawPtr)
  ts_local = table_size
  supplied_bytes = if ps == 4_u64
    Mem.volatile_read_u32(Mem.addr_of(ts_local)).to_u64
  else
    Mem.volatile_read_u64(Mem.addr_of(ts_local))
  end
  ver64 = if ddi_version == 0_u32
    trusted(reason: "read negotiated adapter DDI version for table fill") do
      G_ADAPTER_VER
    end
  else
    0x000C_0000_0000_0000_u64 | ddi_version.to_u64
  end
  if !adp.validate_ddi_table_fill_request(table_type, ver64, ps, supplied_bytes)
    return abi.E_INVALIDARG
  end
  slots = adp.expected_ddi_table_slots(table_type, ver64)
  case table_type
  when abi.D3D12DDI_TABLE_TYPE_DEVICE_CORE, abi.D3D12DDI_TABLE_TYPE_DEVICE_EXT_0075
    fill_device_core_table(p_table, slots)
  when abi.D3D12DDI_TABLE_TYPE_COMMAND_LIST_3D, abi.D3D12DDI_TABLE_TYPE_COMMAND_LIST_COMPUTE, abi.D3D12DDI_TABLE_TYPE_COMMAND_LIST_COPY
    fill_cmd_list_table(p_table, slots)
  when abi.D3D12DDI_TABLE_TYPE_COMMAND_QUEUE_CORE
    fill_cmd_queue_table(p_table, slots)
  when abi.D3D12DDI_TABLE_TYPE_DXGI_BASE_1_6_1
    fill_dxgi_161_table(p_table, slots)
  when _
    return abi.E_INVALIDARG
  end
  abi.S_OK
end

#[extern_c(no_unwind, system)]
def umd12_destroy_device(_hadapter: RawPtr, _hdev: RawPtr)
  trusted(reason: "decrement active D3D12 device count") do
    if G_ACTIVE_DEVICES > 0_u32
      G_ACTIVE_DEVICES = G_ACTIVE_DEVICES - 1_u32
    end
  end
end

# ============================================================================
# 7. Exported Entrypoints: Loader-Lock-Safe DllMain & OpenAdapter12
# ============================================================================

# Strictly loader-lock-safe: calls ONLY DisableThreadLibraryCalls on DLL_PROCESS_ATTACH!
#[export("DllMain", cc: "system")]
pub trusted def dll_main(hinst: RawPtr, reason: UInt32, _reserved: RawPtr) -> Int32
  if reason == 1_u32
    _ = trusted(reason: "loader-lock-safe DisableThreadLibraryCalls on DLL_PROCESS_ATTACH") do
      kernel32.disable_thread_library_calls(hinst)
    end
  end
  1_i32
end

# Canonical D3D12 UMD entrypoint (x64 & x86 __stdcall ret $4).
#[export("OpenAdapter12", cc: "system")]
pub trusted def open_adapter12(p_open_data: RawPtr) -> Int32
  return abi.E_INVALIDARG if Ffi.null?(p_open_data)
  ps = Mem.size_of[RawPtr]().to_i64
  p_adapter_funcs = read_ptr_at(Ffi.ptr_add(p_open_data, 3 * ps))
  return abi.E_INVALIDARG if Ffi.null?(p_adapter_funcs)

  priv = alloc_win_zeroed(128)
  return abi.E_OUTOFMEMORY if Ffi.null?(priv)
  Mem.volatile_write_u32(priv, abi.HELIOS_UMD_PRIVATE_DATA_MAGIC)
  Mem.volatile_write_u64(Ffi.ptr_add(priv, 8), abi.D3D12DDI_BUILD_0084)

  # Write D3D12DDIARG_OPENADAPTER.hAdapter (offset = 1 * ptr_size)
  write_ptr_at(Ffi.ptr_add(p_open_data, ps), priv)

  # Populate all 8 slots of D3D12DDI_ADAPTERFUNCS
  write_table_slot(p_adapter_funcs, 0, Ffi.fn_addr(umd12_calc_private_device_size))
  write_table_slot(p_adapter_funcs, 1, Ffi.fn_addr(umd12_create_device))
  write_table_slot(p_adapter_funcs, 2, Ffi.fn_addr(umd12_close_adapter))
  write_table_slot(p_adapter_funcs, 3, Ffi.fn_addr(umd12_get_supported_versions))
  write_table_slot(p_adapter_funcs, 4, Ffi.fn_addr(umd12_get_caps))
  write_table_slot(p_adapter_funcs, 5, Ffi.fn_addr(umd12_get_optional_ddi_tables))
  write_table_slot(p_adapter_funcs, 6, Ffi.fn_addr(umd12_fill_ddi_table))
  write_table_slot(p_adapter_funcs, 7, Ffi.fn_addr(umd12_destroy_device))
  abi.S_OK
end

# Helios KMD — Freestanding Windows x64 Kernel FFI (`ntoskrnl.exe` + `hal.dll` ONLY)
# Owns:    Audited extern_spec bindings strictly to ntoskrnl.exe and hal.dll,
#          dynamic ExAllocatePool2 / MmMapIoSpaceEx resolution via MmGetSystemRoutineAddress,
#          freestanding memcpy/memset/memmove exports (volatile byte loops, zero SIMD),
#          #[panic_handler], and UTF-16 UNICODE_STRING helpers.
# Flow:    adapter, ddi_*, main -> nt_ffi -> ntoskrnl.exe / hal.dll
# Failure: returns null/NTSTATUS error on allocation or mapping failure; panic triggers KeBugCheckEx

module HeliosKmdNtFfi
freestanding
no_alloc

import wddm_abi as abi

# ============================================================================
# 1. Strict Kernel-Only Imports (`ntoskrnl.exe` + `hal.dll` ONLY)
# ============================================================================

extern_spec("ntoskrnl", link: "ntoskrnl", allocator: :none, sandbox: :none)
  def zw_load_driver(borrows drv_service_name: RawPtr) -> Int32 as "ZwLoadDriver"
  def io_get_device_object_pointer(
    borrows object_name: RawPtr,
    desired_access: UInt32,
    borrows_mut out_file_obj: RawPtr,
    borrows_mut out_dev_obj: RawPtr
  ) -> Int32 as "IoGetDeviceObjectPointer"
  def io_build_device_ioctl(
    ioctl_code: UInt32,
    borrows dev_obj: RawPtr,
    borrows in_buf: RawPtr,
    in_len: UInt32,
    borrows_mut out_buf: RawPtr,
    out_len: UInt32,
    internal_ioctl: UInt8,
    borrows_mut event: RawPtr,
    borrows_mut iosb: RawPtr
  ) -> returns_owned RawPtr as "IoBuildDeviceIoControlRequest"
  def iof_call_driver(borrows dev_obj: RawPtr, consumes irp: RawPtr) -> Int32 as "IofCallDriver"
  def ke_wait_for_single_object(
    borrows obj: RawPtr,
    wait_reason: UInt32,
    wait_mode: UInt8,
    alertable: UInt8,
    borrows timeout: RawPtr
  ) -> Int32 as "KeWaitForSingleObject"
  def obf_dereference_object(consumes obj: RawPtr) as "ObfDereferenceObject"
  def ke_initialize_event(borrows_mut event: RawPtr, event_type: UInt32, state: UInt8) as "KeInitializeEvent"
  def ex_allocate_pool_with_tag(pool_type: UInt32, num_bytes: UInt64, tag: UInt32) -> returns_owned RawPtr as "ExAllocatePoolWithTag"
  def ex_free_pool_with_tag(consumes ptr: RawPtr, tag: UInt32) as "ExFreePoolWithTag"
  def mm_get_system_routine_address(borrows routine_name: RawPtr) -> RawPtr as "MmGetSystemRoutineAddress"
  def mm_map_io_space(phys_addr: Int64, num_bytes: UInt64, cache_type: UInt32) -> returns_owned RawPtr as "MmMapIoSpace"
  def mm_unmap_io_space(consumes base_addr: RawPtr, num_bytes: UInt64) as "MmUnmapIoSpace"
  def zw_open_section(
    borrows_mut out_section_handle: RawPtr,
    desired_access: UInt32,
    borrows object_attributes: RawPtr
  ) -> Int32 as "ZwOpenSection"
  def zw_map_view_of_section(
    borrows section_handle: RawPtr,
    borrows process_handle: RawPtr,
    borrows_mut base_address: RawPtr,
    zero_bits: UInt64,
    commit_size: UInt64,
    borrows_mut section_offset: RawPtr,
    borrows_mut view_size: RawPtr,
    inherit_disposition: UInt32,
    allocation_type: UInt32,
    win32_protect: UInt32
  ) -> Int32 as "ZwMapViewOfSection"
  def zw_unmap_view_of_section(borrows process_handle: RawPtr, borrows base_address: RawPtr) -> Int32 as "ZwUnmapViewOfSection"
  def zw_close(consumes handle: RawPtr) -> Int32 as "ZwClose"
  safe def ke_get_current_irql -> UInt8 as "KeGetCurrentIrql"
  safe def ps_get_current_process_id -> UInt64 as "PsGetCurrentProcessId"
  def ke_bug_check_ex(code: UInt32, p1: UInt64, p2: UInt64, p3: UInt64, p4: UInt64) as "KeBugCheckEx"
  def io_allocate_work_item(borrows dev_obj: RawPtr) -> returns_owned RawPtr as "IoAllocateWorkItem"
  def io_queue_work_item(borrows work_item: RawPtr, borrows worker_fn: RawPtr, queue_type: UInt32, borrows ctx: RawPtr) as "IoQueueWorkItem"
  def io_free_work_item(consumes work_item: RawPtr) as "IoFreeWorkItem"
  def ke_acquire_spin_lock_raise_to_dpc(borrows_mut lock: RawPtr) -> UInt8 as "KeAcquireSpinLockRaiseToDpc"
  def ke_release_spin_lock(borrows_mut lock: RawPtr, old_irql: UInt8) as "KeReleaseSpinLock"
end

extern_spec("hal", link: "hal", allocator: :none, sandbox: :none)
  def ke_query_performance_counter(borrows_mut out_freq: RawPtr) -> Int64 as "KeQueryPerformanceCounter"
  safe def ke_stall_execution_processor(microseconds: UInt32) as "KeStallExecutionProcessor"
end

# ============================================================================
# 2. Pure Freestanding RawPtr <-> UInt64 Helpers & Runtime Hooks
#    (Zero external runtime deps; volatile byte loops prevent LLVM self-calls/XMM)
# ============================================================================

pub trusted def ptr_to_u64(p: RawPtr) -> UInt64
  mut slot: RawPtr = p
  Mem.volatile_read_u64(Mem.addr_of(slot))
end

pub trusted def u64_to_ptr(addr: UInt64) -> RawPtr
  Ffi.ptr_add(Ffi.null, addr)
end

#[panic_handler]
def kmd_panic_handler(msg: StrView, file: StrView, line: Int32) -> Never
  _ = (msg, file)
  trusted(reason: "unrecoverable KMD panic invokes KeBugCheckEx with diagnostic line") do
    ntoskrnl.ke_bug_check_ex(0x00000116_u32, 0x484C4B44_u64, line.to_u64, 0_u64, 0_u64)
  end
  while true
  end
end

#[export("memset")]
pub trusted def kmd_memset(dst: RawPtr, val: Int32, count: UInt64) -> RawPtr
  base = ptr_to_u64(dst)
  return dst if base == 0_u64 || count == 0_u64
  b = (val & 0xFF_i32).to_u8
  mut i: UInt64 = 0_u64
  while i < count
    Mem.volatile_write_u8(base + i, b)
    i += 1_u64
  end
  dst
end

#[export("memcpy")]
pub trusted def kmd_memcpy(dst: RawPtr, src: RawPtr, count: UInt64) -> RawPtr
  d = ptr_to_u64(dst)
  s = ptr_to_u64(src)
  return dst if d == 0_u64 || s == 0_u64 || count == 0_u64 || d == s
  mut i: UInt64 = 0_u64
  while i < count
    Mem.volatile_write_u8(d + i, Mem.volatile_read_u8(s + i))
    i += 1_u64
  end
  dst
end

#[export("memmove")]
pub trusted def kmd_memmove(dst: RawPtr, src: RawPtr, count: UInt64) -> RawPtr
  d = ptr_to_u64(dst)
  s = ptr_to_u64(src)
  return dst if d == 0_u64 || s == 0_u64 || count == 0_u64 || d == s
  if d < s || d >= s + count
    mut i: UInt64 = 0_u64
    while i < count
      Mem.volatile_write_u8(d + i, Mem.volatile_read_u8(s + i))
      i += 1_u64
    end
  else
    mut i: UInt64 = count
    while i > 0_u64
      i -= 1_u64
      Mem.volatile_write_u8(d + i, Mem.volatile_read_u8(s + i))
    end
  end
  dst
end

pub def zero_mem(addr: UInt64, count: UInt64)
  return if addr == 0_u64 || count == 0_u64
  trusted(reason: "zeroes kernel memory via freestanding kmd_memset") do
    _ = kmd_memset(u64_to_ptr(addr), 0_i32, count)
  end
end

pub def copy_mem(dst: UInt64, src: UInt64, count: UInt64)
  return if dst == 0_u64 || src == 0_u64 || count == 0_u64
  trusted(reason: "copies kernel memory via freestanding kmd_memcpy") do
    _ = kmd_memcpy(u64_to_ptr(dst), u64_to_ptr(src), count)
  end
end

# ============================================================================
# 3. Dynamic Kernel API Resolution (`ExAllocatePool2`, `MmMapIoSpaceEx`)
#    Uses static mut pointers initialized once in DriverEntry.
# ============================================================================

static mut G_PFN_EX_ALLOCATE_POOL2: UInt64 = 0_u64
static mut G_PFN_MM_MAP_IO_SPACE_EX: UInt64 = 0_u64

# Reusable static scratch buffer for ASCII -> UTF-16LE UNICODE_STRING resolution in DriverEntry
#[section(".bss")]
#[align(8)]
static mut G_RESOLVE_WBUF: FixedArray[UInt16, 128]

#[section(".bss")]
#[align(8)]
static mut G_RESOLVE_USTR: abi.UnicodeString

pub def init_unicode_from_ascii(ustr_addr: UInt64, wbuf_addr: UInt64, max_chars: UInt64, text: StrView)
  n = if text.size.to_u64 < max_chars - 1_u64 then text.size.to_u64 else max_chars - 1_u64 end
  mut i: UInt64 = 0_u64
  while i < n
    ch = text.byte_at(i.to_size).to_u16
    Mem.volatile_write_u16(wbuf_addr + i * 2_u64, ch)
    i += 1_u64
  end
  Mem.volatile_write_u16(wbuf_addr + n * 2_u64, 0_u16)
  byte_len = (n * 2_u64).to_u16
  max_len = ((n + 1_u64) * 2_u64).to_u16
  Mem.volatile_write_u16(ustr_addr + 0_u64, byte_len)
  Mem.volatile_write_u16(ustr_addr + 2_u64, max_len)
  Mem.volatile_write_u32(ustr_addr + 4_u64, 0_u32)
  Mem.volatile_write_u64(ustr_addr + 8_u64, wbuf_addr)
end

pub def write_wide_ascii(dst_addr: UInt64, max_wchars: UInt64, text: StrView)
  return if dst_addr == 0_u64 || max_wchars == 0_u64
  n = if text.size.to_u64 < max_wchars - 1_u64 then text.size.to_u64 else max_wchars - 1_u64 end
  mut i: UInt64 = 0_u64
  while i < n
    Mem.volatile_write_u16(dst_addr + i * 2_u64, text.byte_at(i.to_size).to_u16)
    i += 1_u64
  end
  Mem.volatile_write_u16(dst_addr + n * 2_u64, 0_u16)
end

pub def resolve_dynamic_nt_apis!
  trusted(reason: "resolves ExAllocatePool2 and MmMapIoSpaceEx via MmGetSystemRoutineAddress at PASSIVE_LEVEL") do
    ustr_addr = ptr_to_u64(Mem.addr_of(G_RESOLVE_USTR))
    wbuf_addr = ptr_to_u64(Mem.addr_of(G_RESOLVE_WBUF))

    init_unicode_from_ascii(ustr_addr, wbuf_addr, 128_u64, "ExAllocatePool2")
    p1 = ntoskrnl.mm_get_system_routine_address(u64_to_ptr(ustr_addr))
    G_PFN_EX_ALLOCATE_POOL2 = ptr_to_u64(p1)

    init_unicode_from_ascii(ustr_addr, wbuf_addr, 128_u64, "MmMapIoSpaceEx")
    p2 = ntoskrnl.mm_get_system_routine_address(u64_to_ptr(ustr_addr))
    G_PFN_MM_MAP_IO_SPACE_EX = ptr_to_u64(p2)
  end
end

# NonPagedPoolNx allocation using ExAllocatePool2 (zero-initialized) with ExAllocatePoolWithTag(512) fallback.
pub trusted def kmd_alloc_zeroed(num_bytes: UInt64, tag: UInt32) -> RawPtr
  return Ffi.null if num_bytes == 0_u64
  trusted(reason: "allocates NonPagedPoolNx memory with Helios pool tag and guarantees zero-init") do
    pfn2 = G_PFN_EX_ALLOCATE_POOL2
    if pfn2 != 0_u64
      Ffi.call_system[RawPtr](u64_to_ptr(pfn2), abi.POOL_FLAG_NON_PAGED, num_bytes, tag)
    else
      p = ntoskrnl.ex_allocate_pool_with_tag(abi.NON_PAGED_POOL_NX, num_bytes, tag)
      if ptr_to_u64(p) != 0_u64
        zero_mem(ptr_to_u64(p), num_bytes)
      end
      p
    end
  end
end

pub trusted def kmd_free_pool(ptr: RawPtr, tag: UInt32)
  return if ptr_to_u64(ptr) == 0_u64
  trusted(reason: "frees NonPagedPoolNx allocation with matching Helios pool tag") do
    ntoskrnl.ex_free_pool_with_tag(ptr, tag)
  end
end

# Maps physical BAR MMIO/SHM range using MmMapIoSpaceEx (PAGE_READWRITE | cache) with MmMapIoSpace fallback.
# cache_mode: 0 = MmNonCached (BAR2 regs), 1 = MmCached WB (BAR4 SHM), 2 = MmWriteCombined (BAR0 FB).
pub def kmd_map_io_space(phys_addr: Int64, num_bytes: UInt64, cache_mode: UInt32) -> UInt64
  return 0_u64 if num_bytes == 0_u64
  trusted(reason: "maps PCI BAR physical address range into kernel virtual address space") do
    pfn_ex = G_PFN_MM_MAP_IO_SPACE_EX
    if pfn_ex != 0_u64
      # PAGE_READWRITE = 0x04; PAGE_NOCACHE = 0x200; PAGE_WRITECOMBINE = 0x400
      prot = if cache_mode == 0_u32
        0x204_u32
      elsif cache_mode == 2_u32
        0x404_u32
      else
        0x004_u32 # Write-Back MmCached
      end
      p = Ffi.call_system[RawPtr](u64_to_ptr(pfn_ex), phys_addr, num_bytes, prot)
      ptr_to_u64(p)
    else
      p = ntoskrnl.mm_map_io_space(phys_addr, num_bytes, cache_mode)
      ptr_to_u64(p)
    end
  end
end

pub def kmd_unmap_io_space(va: UInt64, num_bytes: UInt64)
  return if va == 0_u64 || num_bytes == 0_u64
  trusted(reason: "unmaps PCI BAR kernel mapping on StopDevice/RemoveDevice") do
    ntoskrnl.mm_unmap_io_space(u64_to_ptr(va), num_bytes)
  end
end

pub def current_irql -> UInt8
  ntoskrnl.ke_get_current_irql
end

pub def current_process_id -> UInt32
  (ntoskrnl.ps_get_current_process_id & 0xFFFFFFFF_u64).to_u32
end

pub def query_qpc(out_freq_addr: UInt64) -> Int64
  trusted(reason: "reads monotonic HAL performance counter") do
    hal.ke_query_performance_counter(u64_to_ptr(out_freq_addr))
  end
end

# ============================================================================
# 4. BSOD-Proof User SHM Mapping via \Device\PhysicalMemory Section VAD
#    (RFC-0003 KMD-10: NEVER uses MmMapLockedPagesSpecifyCache(UserMode)!)
# ============================================================================

# OBJ_CASE_INSENSITIVE (0x40) | OBJ_KERNEL_HANDLE (0x200) = 0x240
pub const OBJ_KERNEL_CASE_INSENSITIVE: UInt32 = 0x00000240_u32
pub const SECTION_MAP_READ: UInt32            = 0x0004_u32
pub const SECTION_MAP_WRITE: UInt32           = 0x0002_u32
pub const VIEW_UNMAP: UInt32                  = 2_u32
pub const PAGE_READONLY: UInt32               = 0x02_u32
pub const PAGE_READWRITE: UInt32              = 0x04_u32

# NtCurrentProcess() pseudo-handle = (HANDLE)-1
pub const NT_CURRENT_PROCESS_U64: UInt64      = 0xFFFFFFFFFFFFFFFF_u64

pub def map_physical_section_to_current_process(
  phys_offset: UInt64,
  length_bytes: UInt64,
  read_only: Bool,
  wow64_sub: Bool,
  out_user_va_addr: UInt64
) -> Int32
  # Must execute strictly at PASSIVE_LEVEL!
  return abi.STATUS_INVALID_PARAMETER if current_irql != 0_u8
  return abi.STATUS_INVALID_PARAMETER if length_bytes == 0_u64 || (phys_offset % 4096_u64) != 0_u64 || (length_bytes % 4096_u64) != 0_u64

  # Small stack locals (total < 160 B, strictly << 2048 B stack cap)
  mut wbuf: FixedArray[UInt16, 32] = FixedArray.filled(0_u16)
  mut ustr = abi.UnicodeString.new(length: 0_u16, maximum_length: 0_u16, _pad: 0_u32, buffer: Ffi.null)
  mut oa = abi.ObjectAttributes.new(
    length: 48_u32, _pad0: 0_u32, root_directory: Ffi.null, object_name: Ffi.null,
    attributes: OBJ_KERNEL_CASE_INSENSITIVE, _pad1: 0_u32,
    security_descriptor: Ffi.null, security_quality_of_service: Ffi.null
  )
  mut h_sec: UInt64 = 0_u64
  mut base_va: UInt64 = 0_u64
  mut sec_off: UInt64 = phys_offset
  mut view_sz: UInt64 = length_bytes
  # For 32-bit WoW64 callers, ZeroBits = 1 (< 21) guarantees a < 2 GiB VA (<= 0x7FFFFFFF)!
  zero_bits: UInt64 = if wow64_sub then 1_u64 else 0_u64 end

  trusted(reason: "BSOD-proof ESC_MAP_SHM_USER via ZwOpenSection(\\Device\\PhysicalMemory, OBJ_KERNEL_HANDLE) + ZwMapViewOfSection(NtCurrentProcess(), ViewUnmap)") do
    ustr_addr = ptr_to_u64(Mem.addr_of(ustr))
    wbuf_addr = ptr_to_u64(Mem.addr_of(wbuf))
    init_unicode_from_ascii(ustr_addr, wbuf_addr, 32_u64, "\\Device\\PhysicalMemory")
    oa.object_name = u64_to_ptr(ustr_addr)

    access = if read_only then SECTION_MAP_READ else SECTION_MAP_READ | SECTION_MAP_WRITE end
    st_open = ntoskrnl.zw_open_section(
      Mem.addr_of(h_sec),
      access,
      Mem.addr_of(oa)
    )
    return st_open if !abi.nt_success?(st_open)

    prot = if read_only then PAGE_READONLY else PAGE_READWRITE end
    st_map = ntoskrnl.zw_map_view_of_section(
      u64_to_ptr(h_sec),
      u64_to_ptr(NT_CURRENT_PROCESS_U64),
      Mem.addr_of(base_va),
      zero_bits,
      0_u64,
      Mem.addr_of(sec_off),
      Mem.addr_of(view_sz),
      VIEW_UNMAP,
      0_u32,
      prot
    )
    # Unconditionally close kernel section handle immediately after view creation!
    _ = ntoskrnl.zw_close(u64_to_ptr(h_sec))
    return st_map if !abi.nt_success?(st_map)

    Mem.volatile_write_u64(out_user_va_addr, base_va)
    abi.STATUS_SUCCESS
  end
end

pub def unmap_user_section_view(user_va: UInt64) -> Int32
  return abi.STATUS_INVALID_PARAMETER if current_irql != 0_u8 || user_va == 0_u64
  trusted(reason: "unmaps Section VAD view from current process via ZwUnmapViewOfSection") do
    ntoskrnl.zw_unmap_view_of_section(u64_to_ptr(NT_CURRENT_PROCESS_U64), u64_to_ptr(user_va))
  end
end

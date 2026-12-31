# Helios Client Core — Freestanding Win32 HeapAlloc/HeapReAlloc/HeapFree Hooks (`no_alloc`)
# Owns:    kernel32.dll-only heap allocator hooks, aligned block arithmetic, Win32 timing/yield helpers
# Flow:    helios_{umd11,ogl,umd12} -> win_heap -> kernel32.dll (zero CRT / msvcrt / demantoid-rt-core)
# Failure: returns Ffi.null on OOM or invalid alignment/size without panicking or recursing
# Debug:   Verified by helios-client-core/tests/client_core_test.dm & win32 x64/x86 cross-compile gates

module HeliosClientWinHeap
no_alloc

# ============================================================================
# 0. Pure-Demantoid Freestanding Pointer & Memory Primitives (Zero CRT / Zero `std.os.ffi`)
# ============================================================================

# Converts `RawPtr` to widened `UInt64` safely on both 64-bit (`x86_64`) and 32-bit (`i686`) targets.
pub trusted def fs_ptr_to_u64(p: RawPtr) -> UInt64
  mut slot: RawPtr = p
  if Mem.size_of[RawPtr]() == 8_u64
    Mem.volatile_read_u64(Mem.addr_of(slot))
  else
    Mem.volatile_read_u32(Mem.addr_of(slot)).to_u64
  end
end

# Converts `UInt64` address to `RawPtr` safely on both 64-bit (`x86_64`) and 32-bit (`i686`) targets.
pub trusted def fs_u64_to_ptr(addr: UInt64) -> RawPtr
  mut slot: RawPtr = Ffi.null
  if Mem.size_of[RawPtr]() == 8_u64
    Mem.volatile_write_u64(Mem.addr_of(slot), addr)
  else
    Mem.volatile_write_u32(Mem.addr_of(slot), addr.to_u32)
  end
  slot
end

# Freestanding non-overlapping / forward byte copy (zero CRT `memcpy`/`memmove` imports).
pub trusted def fs_copy_bytes!(dst: RawPtr, src: RawPtr, len: UInt64)
  return if len == 0_u64 || Ffi.null?(dst) || Ffi.null?(src)
  mut i: UInt64 = 0_u64
  while i + 8_u64 <= len
    w = Mem.volatile_read_u64(Ffi.ptr_add(src, i.to_i64))
    Mem.volatile_write_u64(Ffi.ptr_add(dst, i.to_i64), w)
    i += 8_u64
  end
  while i < len
    b = Mem.volatile_read_u8(Ffi.ptr_add(src, i.to_i64))
    Mem.volatile_write_u8(Ffi.ptr_add(dst, i.to_i64), b)
    i += 1_u64
  end
end

# Freestanding byte zero-fill (zero CRT `memset` imports).
pub trusted def fs_zero_bytes!(dst: RawPtr, len: UInt64)
  return if len == 0_u64 || Ffi.null?(dst)
  mut i: UInt64 = 0_u64
  while i + 8_u64 <= len
    Mem.volatile_write_u64(Ffi.ptr_add(dst, i.to_i64), 0_u64)
    i += 8_u64
  end
  while i < len
    Mem.volatile_write_u8(Ffi.ptr_add(dst, i.to_i64), 0_u8)
    i += 1_u64
  end
end

# ============================================================================
# 1. Win32 Heap Constants & Verified Aligned-Allocation Arithmetic
# ============================================================================

pub const WIN_HEAP_ZERO_MEMORY: UInt32 = 0x0000_0008_u32
pub const WIN_HEAP_DEFAULT_ALIGN: UInt64 = 16_u64
pub const WIN_HEAP_MAX_ALLOC_BYTES: UInt64 = 1073741824_u64 # 1 GiB single-block cap
pub const WIN_HEAP_MAX_ALIGN: UInt64 = 65536_u64            # 64 KiB max alignment
pub const WIN_HEAP_PTR_HEADER_BYTES: UInt64 = 8_u64         # Fixed 8B slot storing raw base ptr

# Proves whether `align` is a supported power-of-2 alignment in `[1, 65536]`.
pub verified total def win_heap_align_valid?(align: UInt64) -> res: Bool
  ensures align == 0_u64 ==> !res
  ensures align > 65536_u64 ==> !res
  ensures res ==> (align >= 1_u64 && align <= 65536_u64 && (align & (align - 1_u64)) == 0_u64)

  if align == 0_u64 || align > WIN_HEAP_MAX_ALIGN
    false
  else
    (align & (align - 1_u64)) == 0_u64
  end
end

# Effective alignment clamped to at least 8 bytes (so the preceding raw-pointer header is 8B-aligned).
pub verified total def win_heap_effective_align(align: UInt64) -> res: UInt64
  requires win_heap_align_valid?(align)
  ensures  res >= 8_u64 && res <= 65536_u64
  ensures  res >= align
  ensures  (res & (res - 1_u64)) == 0_u64

  if align < 8_u64
    8_u64
  else
    align
  end
end

# Total raw Win32 HeapAlloc request size needed to guarantee an aligned payload plus 8-byte base header.
pub verified total def win_heap_raw_alloc_size(size: UInt64, align: UInt64) -> res: UInt64
  requires size <= 1073741824_u64
  requires win_heap_align_valid?(align)
  ensures  res >= size
  ensures  res <= 1073741824_u64 + 65536_u64 + 8_u64

  eff = win_heap_effective_align(align)
  if eff <= WIN_HEAP_DEFAULT_ALIGN
    if size == 0_u64 then 1_u64 else size end
  else
    # Reserve `eff + 8` extra bytes so `align_up(raw + 8, eff)` leaves room for the 8B back-pointer
    payload = if size == 0_u64 then 1_u64 else size end
    payload + eff + WIN_HEAP_PTR_HEADER_BYTES
  end
end

# Computes the aligned user address inside a raw block of address `raw_addr` for `align > 16`.
pub verified total def win_heap_align_user_addr(raw_addr: UInt64, align: UInt64) -> res: UInt64
  requires align > 16_u64 && align <= 65536_u64
  requires (align & (align - 1_u64)) == 0_u64
  requires raw_addr <= UInt64::MAX - 65536_u64 - 8_u64
  ensures  res >= raw_addr + 8_u64
  ensures  res <= raw_addr + 8_u64 + (align - 1_u64)
  ensures  align == 32_u64 ==> (res % 32_u64) == 0_u64
  ensures  align == 64_u64 ==> (res % 64_u64) == 0_u64
  ensures  align == 256_u64 ==> (res % 256_u64) == 0_u64
  ensures  align == 4096_u64 ==> (res % 4096_u64) == 0_u64

  min_user = raw_addr + WIN_HEAP_PTR_HEADER_BYTES
  rem = min_user % align
  if rem == 0_u64
    min_user
  else
    min_user + (align - rem)
  end
end

# ============================================================================
# 2. Win32 `kernel32.dll` Imports (`__stdcall` on x86, Win64 ABI on x64)
# ============================================================================

#[cfg(os = "windows")]
extern_spec("kernel32", cc: :system)
  def win32_get_process_heap -> RawPtr as "GetProcessHeap"
  def win32_heap_alloc(heap: RawPtr, flags: UInt32, bytes: RawPtr) -> RawPtr as "HeapAlloc"
  def win32_heap_realloc(heap: RawPtr, flags: UInt32, mem: RawPtr, bytes: RawPtr) -> RawPtr as "HeapReAlloc"
  def win32_heap_free(heap: RawPtr, flags: UInt32, mem: RawPtr) -> Int32 as "HeapFree"
  def win32_switch_to_thread -> Int32 as "SwitchToThread"
  def win32_sleep(ms: UInt32) as "Sleep"
  def win32_query_perf_counter(out_cnt: RawPtr) -> Int32 as "QueryPerformanceCounter"
  def win32_query_perf_freq(out_freq: RawPtr) -> Int32 as "QueryPerformanceFrequency"
end

# ============================================================================
# 3. Cross-Platform Aligned Heap Primitives (`kernel32.dll` on Windows)
# ============================================================================

#[cfg(os = "windows")]
def win_raw_alloc_impl(size: UInt64, align: UInt64, zeroed: Bool) -> RawPtr
  return Ffi.null if size > WIN_HEAP_MAX_ALLOC_BYTES || !win_heap_align_valid?(align)
  eff = win_heap_effective_align(align)
  raw_sz = win_heap_raw_alloc_size(size, align)
  flags = if zeroed then WIN_HEAP_ZERO_MEMORY else 0_u32 end
  heap = trusted(reason: "acquire Win32 process heap handle from kernel32.dll") do
    kernel32.win32_get_process_heap
  end
  return Ffi.null if Ffi.null?(heap)
  raw_ptr = trusted(reason: "allocate freestanding UMD memory via kernel32!HeapAlloc") do
    kernel32.win32_heap_alloc(heap, flags, fs_u64_to_ptr(raw_sz))
  end
  return Ffi.null if Ffi.null?(raw_ptr)
  return raw_ptr if eff <= WIN_HEAP_DEFAULT_ALIGN
  raw_u64 = trusted(reason: "convert raw Win32 HeapAlloc ptr to UInt64") do
    fs_ptr_to_u64(raw_ptr)
  end
  return Ffi.null if raw_u64 > UInt64::MAX - WIN_HEAP_MAX_ALIGN - WIN_HEAP_PTR_HEADER_BYTES
  user_u64 = win_heap_align_user_addr(raw_u64, eff)
  trusted(reason: "store original HeapAlloc pointer right before over-aligned user pointer") do
    Mem.volatile_write_u64(fs_u64_to_ptr(user_u64 - WIN_HEAP_PTR_HEADER_BYTES), raw_u64)
    fs_u64_to_ptr(user_u64)
  end
end

#[cfg(os = "windows")]
def win_raw_free_impl(ptr: RawPtr, align: UInt64)
  return if Ffi.null?(ptr)
  heap = trusted(reason: "acquire Win32 process heap handle for HeapFree") do
    kernel32.win32_get_process_heap
  end
  return if Ffi.null?(heap)
  eff = if win_heap_align_valid?(align) then win_heap_effective_align(align) else WIN_HEAP_DEFAULT_ALIGN end
  raw_ptr = if eff <= WIN_HEAP_DEFAULT_ALIGN
    ptr
  else
    trusted(reason: "read original HeapAlloc pointer stored before over-aligned pointer") do
      user_u64 = fs_ptr_to_u64(ptr)
      raw_u64 = Mem.volatile_read_u64(fs_u64_to_ptr(user_u64 - WIN_HEAP_PTR_HEADER_BYTES))
      fs_u64_to_ptr(raw_u64)
    end
  end
  trusted(reason: "release freestanding UMD memory via kernel32!HeapFree") do
    _ = kernel32.win32_heap_free(heap, 0_u32, raw_ptr)
  end
end

#[cfg(os = "windows")]
def win_raw_realloc_impl(ptr: RawPtr, old_size: UInt64, new_size: UInt64, align: UInt64) -> RawPtr
  return win_raw_alloc_impl(new_size, align, false) if Ffi.null?(ptr)
  return Ffi.null if new_size > WIN_HEAP_MAX_ALLOC_BYTES || !win_heap_align_valid?(align)
  eff = win_heap_effective_align(align)
  if eff <= WIN_HEAP_DEFAULT_ALIGN
    heap = trusted(reason: "acquire Win32 process heap handle for HeapReAlloc") do
      kernel32.win32_get_process_heap
    end
    return Ffi.null if Ffi.null?(heap)
    req_sz = if new_size == 0_u64 then 1_u64 else new_size end
    return trusted(reason: "resize default-aligned block via kernel32!HeapReAlloc") do
      kernel32.win32_heap_realloc(heap, 0_u32, ptr, fs_u64_to_ptr(req_sz))
    end
  end
  # Over-aligned realloc: allocate fresh aligned block, copy min(old, new), free old
  np = win_raw_alloc_impl(new_size, align, false)
  return Ffi.null if Ffi.null?(np)
  copy_len = if old_size < new_size then old_size else new_size end
  if copy_len > 0_u64
    trusted(reason: "copy over-aligned realloc payload bytes before freeing old block") do
      fs_copy_bytes!(np, ptr, copy_len)
    end
  end
  win_raw_free_impl(ptr, align)
  np
end

#[cfg(not(os = "windows"))]
extern_spec("libc")
  def ci_malloc(bytes: Size) -> RawPtr as "malloc"
  def ci_free(ptr: RawPtr) as "free"
  def ci_usleep(usec: UInt32) -> Int32 as "usleep"
end

#[cfg(not(os = "windows"))]
def win_raw_alloc_impl(size: UInt64, align: UInt64, zeroed: Bool) -> RawPtr
  return Ffi.null if size > WIN_HEAP_MAX_ALLOC_BYTES || !win_heap_align_valid?(align)
  eff = win_heap_effective_align(align)
  raw_sz = win_heap_raw_alloc_size(size, align)
  raw_ptr = trusted(reason: "host-CI test allocation for win_heap parity") do
    libc.ci_malloc(raw_sz.to_size)
  end
  return Ffi.null if Ffi.null?(raw_ptr)
  if zeroed
    trusted(reason: "zero-initialize host-CI win_heap test block") do
      fs_zero_bytes!(raw_ptr, raw_sz)
    end
  end
  return raw_ptr if eff <= WIN_HEAP_DEFAULT_ALIGN
  raw_u64 = trusted(reason: "convert host-CI malloc ptr to UInt64") do
    fs_ptr_to_u64(raw_ptr)
  end
  return Ffi.null if raw_u64 > UInt64::MAX - WIN_HEAP_MAX_ALIGN - WIN_HEAP_PTR_HEADER_BYTES
  user_u64 = win_heap_align_user_addr(raw_u64, eff)
  trusted(reason: "store raw base pointer before over-aligned host-CI test pointer") do
    Mem.volatile_write_u64(fs_u64_to_ptr(user_u64 - WIN_HEAP_PTR_HEADER_BYTES), raw_u64)
    fs_u64_to_ptr(user_u64)
  end
end

#[cfg(not(os = "windows"))]
def win_raw_free_impl(ptr: RawPtr, align: UInt64)
  return if Ffi.null?(ptr)
  eff = if win_heap_align_valid?(align) then win_heap_effective_align(align) else WIN_HEAP_DEFAULT_ALIGN end
  raw_ptr = if eff <= WIN_HEAP_DEFAULT_ALIGN
    ptr
  else
    trusted(reason: "read raw base pointer before freeing over-aligned host-CI block") do
      user_u64 = fs_ptr_to_u64(ptr)
      raw_u64 = Mem.volatile_read_u64(fs_u64_to_ptr(user_u64 - WIN_HEAP_PTR_HEADER_BYTES))
      fs_u64_to_ptr(raw_u64)
    end
  end
  trusted(reason: "free host-CI win_heap test block") do
    libc.ci_free(raw_ptr)
  end
end

#[cfg(not(os = "windows"))]
def win_raw_realloc_impl(ptr: RawPtr, old_size: UInt64, new_size: UInt64, align: UInt64) -> RawPtr
  return win_raw_alloc_impl(new_size, align, false) if Ffi.null?(ptr)
  np = win_raw_alloc_impl(new_size, align, false)
  return Ffi.null if Ffi.null?(np)
  copy_len = if old_size < new_size then old_size else new_size end
  if copy_len > 0_u64
    trusted(reason: "copy host-CI win_heap realloc payload bytes") do
      fs_copy_bytes!(np, ptr, copy_len)
    end
  end
  win_raw_free_impl(ptr, align)
  np
end

pub trusted def win_heap_alloc(size: UInt64, align: UInt64) -> RawPtr
  win_raw_alloc_impl(size, align, false)
end

pub trusted def win_heap_alloc_zeroed(size: UInt64, align: UInt64) -> RawPtr
  win_raw_alloc_impl(size, align, true)
end

pub trusted def win_heap_realloc(ptr: RawPtr, old_size: UInt64, new_size: UInt64, align: UInt64) -> RawPtr
  win_raw_realloc_impl(ptr, old_size, new_size, align)
end

pub trusted def win_heap_free(ptr: RawPtr, _size: UInt64, align: UInt64)
  win_raw_free_impl(ptr, align)
end

# ============================================================================
# 4. Freestanding Windows Allocator Hooks (`#[alloc]`, `#[free]`, `#[realloc]`)
# ============================================================================

#[cfg(all(freestanding, os = "windows"))]
#[alloc]
def helios_win_dm_alloc(size: UInt64, align: UInt64) -> RawPtr
  win_raw_alloc_impl(size, align, false)
end

#[cfg(all(freestanding, os = "windows"))]
#[free]
def helios_win_dm_free(ptr: RawPtr, _size: UInt64, align: UInt64)
  win_raw_free_impl(ptr, align)
end

#[cfg(all(freestanding, os = "windows"))]
#[realloc]
def helios_win_dm_realloc(ptr: RawPtr, old_size: UInt64, new_size: UInt64, align: UInt64) -> RawPtr
  win_raw_realloc_impl(ptr, old_size, new_size, align)
end

# ============================================================================
# 5. Freestanding Win32 Yield / Sleep / High-Res Clock Helpers (`kernel32.dll`)
# ============================================================================

#[cfg(os = "windows")]
pub def win_thread_yield!
  trusted(reason: "yield Windows UMD thread slice via kernel32!SwitchToThread") do
    _ = kernel32.win32_switch_to_thread
  end
end

#[cfg(not(os = "windows"))]
pub def win_thread_yield!
  Cpu.spin_hint
end

#[cfg(os = "windows")]
pub def win_sleep_ms!(ms: UInt32)
  trusted(reason: "sleep Windows UMD waiter via kernel32!Sleep") do
    kernel32.win32_sleep(ms)
  end
end

#[cfg(not(os = "windows"))]
pub def win_sleep_ms!(ms: UInt32)
  us = if ms > 1000_u32 then 1000000_u32 else ms * 1000_u32 end
  trusted(reason: "host-CI sleep matching Win32 Sleep(ms)") do
    _ = libc.ci_usleep(us)
  end
end

#[cfg(os = "windows")]
pub def win_qpc_now -> UInt64
  mut q: UInt64 = 0_u64
  trusted(reason: "read Win32 QueryPerformanceCounter from kernel32.dll") do
    _ = kernel32.win32_query_perf_counter(Mem.addr_of(q))
  end
  q
end

#[cfg(not(os = "windows"))]
pub def win_qpc_now -> UInt64
  0_u64
end

#[cfg(os = "windows")]
pub def win_qpc_freq -> UInt64
  mut f: UInt64 = 10000000_u64
  trusted(reason: "read Win32 QueryPerformanceFrequency from kernel32.dll") do
    _ = kernel32.win32_query_perf_freq(Mem.addr_of(f))
  end
  if f == 0_u64 then 10000000_u64 else f end
end

#[cfg(not(os = "windows"))]
pub def win_qpc_freq -> UInt64
  10000000_u64
end

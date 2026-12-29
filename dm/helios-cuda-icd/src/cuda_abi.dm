# Helios CUDA Driver API Shim — Freestanding C-ABI Exports (`no_alloc`, 0 undefined symbols)
#
# Exports 21 canonical CUDA Driver API (`libcuda.so.1` / `nvcuda.dll`) C-ABI entrypoints
# plus 2 freestanding shim config/reset helpers using `#[export("...")]` +
# `#[extern_c(no_unwind)]` with ZERO libc or runtime dependencies, compiling cleanly to:
#   - Linux ELF64 shared library (`libhelios_cuda_icd_dm.so`, 0 undefined symbols)
#   - Windows PE32+ x86-64 DLL (`helios_cuda_icd_dm_x64.dll`, 0 strong undefined symbols)

module HeliosCudaIcdAbi
no_alloc

import cuda_core as cc

# ============================================================================
# 1. Freestanding Global Shim State (0 Alloc, 0 libc, 0 dm_rt)
# ============================================================================

static mut G_INITIALIZED: UInt32 = 0_u32
static mut G_DEVICE_COUNT: Int32 = 1_i32
static mut G_TOTAL_MEM_BYTES: UInt64 = 25769803776_u64 # 24 GiB default (RTX A5000)
static mut G_CC_MAJOR: Int32 = 8_i32
static mut G_CC_MINOR: Int32 = 6_i32
static mut G_NEXT_CTX_ID: UInt64 = 1_u64
static mut G_ACTIVE_CTX_ID: UInt64 = 0_u64
static mut G_NEXT_DPTR: UInt64 = 0x0000_7000_0000_0000_u64
static mut G_NEXT_STREAM_ID: UInt64 = 1_u64
static mut G_NEXT_EVENT_ID: UInt64 = 1_u64

def strview_eq?(a: StrView, b: StrView) -> Bool
  n = a.size
  return false if n != b.size
  i = 0
  while i < n
    return false if a.byte_at(i) != b.byte_at(i)
    i += 1
  end
  true
end

pub def cstr_ptr_eq?(cstr_ptr: RawPtr, expected: StrView) -> Bool
  return false if Ffi.null?(cstr_ptr)
  n = expected.size
  i = 0
  while i < n
    b = Mem.volatile_read_u8(Ffi.ptr_add(cstr_ptr, i))
    return false if b != expected.byte_at(i)
    i += 1
  end
  Mem.volatile_read_u8(Ffi.ptr_add(cstr_ptr, n)) == 0_u8
end

def shim_initialized? -> Bool
  trusted(reason: "read freestanding CUDA shim init state") do
    Mem.volatile_read_u32(Mem.addr_of(G_INITIALIZED)) != 0_u32
  end
end

def shim_device_count -> Int32
  trusted(reason: "read freestanding CUDA shim device count") do
    Mem.volatile_read_u32(Mem.addr_of(G_DEVICE_COUNT)).to_i32
  end
end

def shim_active_ctx -> UInt64
  trusted(reason: "read freestanding CUDA shim active context id") do
    Mem.volatile_read_u64(Mem.addr_of(G_ACTIVE_CTX_ID))
  end
end

# Configures the advertised virtual GPU properties for the freestanding C-ABI shim.
#[export("helios_cuda_configure_shim")]
#[extern_c(no_unwind)]
pub def helios_cuda_configure_shim(
  device_count: Int32,
  total_mem_bytes: UInt64,
  cc_major: Int32,
  cc_minor: Int32
) -> UInt32
  return cc.CUDA_ERROR_INVALID_VALUE if device_count < 0_i32 || device_count > 16_i32
  trusted(reason: "configure freestanding CUDA shim GPU metadata") do
    Mem.volatile_write_u32(Mem.addr_of(G_DEVICE_COUNT), device_count.to_u32)
    Mem.volatile_write_u64(Mem.addr_of(G_TOTAL_MEM_BYTES), total_mem_bytes)
    Mem.volatile_write_u32(Mem.addr_of(G_CC_MAJOR), cc_major.to_u32)
    Mem.volatile_write_u32(Mem.addr_of(G_CC_MINOR), cc_minor.to_u32)
  end
  cc.CUDA_SUCCESS
end

# Resets freestanding shim state (for deterministic C11 / unit test harnesses).
#[export("helios_cuda_reset_shim")]
#[extern_c(no_unwind)]
pub def helios_cuda_reset_shim -> UInt32
  trusted(reason: "reset freestanding CUDA shim state") do
    Mem.volatile_write_u32(Mem.addr_of(G_INITIALIZED), 0_u32)
    Mem.volatile_write_u32(Mem.addr_of(G_DEVICE_COUNT), 1_u32)
    Mem.volatile_write_u64(Mem.addr_of(G_TOTAL_MEM_BYTES), 25769803776_u64)
    Mem.volatile_write_u32(Mem.addr_of(G_CC_MAJOR), 8_u32)
    Mem.volatile_write_u32(Mem.addr_of(G_CC_MINOR), 6_u32)
    Mem.volatile_write_u64(Mem.addr_of(G_NEXT_CTX_ID), 1_u64)
    Mem.volatile_write_u64(Mem.addr_of(G_ACTIVE_CTX_ID), 0_u64)
    Mem.volatile_write_u64(Mem.addr_of(G_NEXT_DPTR), 0x0000_7000_0000_0000_u64)
    Mem.volatile_write_u64(Mem.addr_of(G_NEXT_STREAM_ID), 1_u64)
    Mem.volatile_write_u64(Mem.addr_of(G_NEXT_EVENT_ID), 1_u64)
  end
  cc.CUDA_SUCCESS
end

# ============================================================================
# 2. Exported CUDA Driver API C-ABI Entrypoints (`#[export("cu*")]`)
# ============================================================================

#[export("cuInit")]
#[extern_c(no_unwind)]
pub def cu_init(flags: UInt32) -> UInt32
  return cc.CUDA_ERROR_INVALID_VALUE if !cc.cuda_init_flags_valid?(flags)
  return cc.CUDA_ERROR_NO_DEVICE if shim_device_count <= 0_i32
  trusted(reason: "mark freestanding CUDA shim initialized") do
    Mem.volatile_write_u32(Mem.addr_of(G_INITIALIZED), 1_u32)
  end
  cc.CUDA_SUCCESS
end

#[export("cuDriverGetVersion")]
#[extern_c(no_unwind)]
pub def cu_driver_get_version(driver_version: RawPtr) -> UInt32
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(driver_version)
  Mem.volatile_write_u32(driver_version, cc.HELIOS_CUDA_DRIVER_VERSION.to_u32)
  cc.CUDA_SUCCESS
end

#[export("cuDeviceGetCount")]
#[extern_c(no_unwind)]
pub def cu_device_get_count(count: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(count)
  Mem.volatile_write_u32(count, shim_device_count.to_u32)
  cc.CUDA_SUCCESS
end

#[export("cuDeviceGet")]
#[extern_c(no_unwind)]
pub def cu_device_get(device: RawPtr, ordinal: Int32) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(device)
  return cc.CUDA_ERROR_INVALID_VALUE if !cc.cuda_device_ordinal_valid?(ordinal, shim_device_count)
  Mem.volatile_write_u32(device, ordinal.to_u32)
  cc.CUDA_SUCCESS
end

#[export("cuDeviceTotalMem_v2")]
#[extern_c(no_unwind)]
pub def cu_device_total_mem_v2(bytes: RawPtr, dev: Int32) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(bytes)
  return cc.CUDA_ERROR_INVALID_DEVICE if !cc.cuda_device_ordinal_valid?(dev, shim_device_count)
  total = trusted(reason: "read configured VRAM byte capacity") do
    Mem.volatile_read_u64(Mem.addr_of(G_TOTAL_MEM_BYTES))
  end
  Mem.volatile_write_u64(bytes, total)
  cc.CUDA_SUCCESS
end

#[export("cuDeviceTotalMem")]
#[extern_c(no_unwind)]
pub def cu_device_total_mem(bytes: RawPtr, dev: Int32) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(bytes)
  return cc.CUDA_ERROR_INVALID_DEVICE if !cc.cuda_device_ordinal_valid?(dev, shim_device_count)
  total = trusted(reason: "read configured VRAM byte capacity") do
    Mem.volatile_read_u64(Mem.addr_of(G_TOTAL_MEM_BYTES))
  end
  clamped = if total > 0xFFFFFFFF_u64 then 0xFFFFFFFF_u32 else total.to_u32 end
  Mem.volatile_write_u32(bytes, clamped)
  cc.CUDA_SUCCESS
end

#[export("cuDeviceGetAttribute")]
#[extern_c(no_unwind)]
pub def cu_device_get_attribute(pi: RawPtr, attrib: Int32, dev: Int32) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(pi)
  return cc.CUDA_ERROR_INVALID_DEVICE if !cc.cuda_device_ordinal_valid?(dev, shim_device_count)
  val: Int32 = if attrib == cc.CU_DEVICE_ATTR_COMPUTE_CAPABILITY_MAJOR
    trusted(reason: "read compute capability major") do Mem.volatile_read_u32(Mem.addr_of(G_CC_MAJOR)).to_i32 end
  elsif attrib == cc.CU_DEVICE_ATTR_COMPUTE_CAPABILITY_MINOR
    trusted(reason: "read compute capability minor") do Mem.volatile_read_u32(Mem.addr_of(G_CC_MINOR)).to_i32 end
  elsif attrib == cc.CU_DEVICE_ATTR_MAX_THREADS_PER_BLOCK
    1024_i32
  else
    return cc.CUDA_ERROR_INVALID_VALUE
  end
  Mem.volatile_write_u32(pi, val.to_u32)
  cc.CUDA_SUCCESS
end

#[export("cuDeviceComputeCapability")]
#[extern_c(no_unwind)]
pub def cu_device_compute_capability(major: RawPtr, minor: RawPtr, dev: Int32) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(major) || Ffi.null?(minor)
  return cc.CUDA_ERROR_INVALID_DEVICE if !cc.cuda_device_ordinal_valid?(dev, shim_device_count)
  maj = trusted(reason: "read compute capability major") do Mem.volatile_read_u32(Mem.addr_of(G_CC_MAJOR)) end
  min = trusted(reason: "read compute capability minor") do Mem.volatile_read_u32(Mem.addr_of(G_CC_MINOR)) end
  Mem.volatile_write_u32(major, maj)
  Mem.volatile_write_u32(minor, min)
  cc.CUDA_SUCCESS
end

#[export("cuCtxCreate_v2")]
#[extern_c(no_unwind)]
pub def cu_ctx_create_v2(pctx: RawPtr, _flags: UInt32, dev: Int32) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(pctx)
  return cc.CUDA_ERROR_INVALID_DEVICE if !cc.cuda_device_ordinal_valid?(dev, shim_device_count)
  ctx_id = trusted(reason: "allocate next CUDA context id") do
    cur = Mem.volatile_read_u64(Mem.addr_of(G_NEXT_CTX_ID))
    Mem.volatile_write_u64(Mem.addr_of(G_NEXT_CTX_ID), cur + 1_u64)
    Mem.volatile_write_u64(Mem.addr_of(G_ACTIVE_CTX_ID), cur)
    cur
  end
  Mem.volatile_write_u64(pctx, ctx_id)
  cc.CUDA_SUCCESS
end

#[export("cuCtxDestroy_v2")]
#[extern_c(no_unwind)]
pub def cu_ctx_destroy_v2(ctx: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_HANDLE if Ffi.null?(ctx)
  trusted(reason: "clear active CUDA context id") do
    Mem.volatile_write_u64(Mem.addr_of(G_ACTIVE_CTX_ID), 0_u64)
  end
  cc.CUDA_SUCCESS
end

#[export("cuCtxGetApiVersion")]
#[extern_c(no_unwind)]
pub def cu_ctx_get_api_version(ctx: RawPtr, version: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(version)
  return cc.CUDA_ERROR_INVALID_HANDLE if Ffi.null?(ctx) && shim_active_ctx == 0_u64
  Mem.volatile_write_u32(version, cc.HELIOS_CUDA_CTX_API_VERSION)
  cc.CUDA_SUCCESS
end

#[export("cuCtxSynchronize")]
#[extern_c(no_unwind)]
pub def cu_ctx_synchronize -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_HANDLE if shim_active_ctx == 0_u64
  cc.CUDA_SUCCESS
end

#[export("cuMemAlloc_v2")]
#[extern_c(no_unwind)]
pub def cu_mem_alloc_v2(dptr: RawPtr, byte_size: Size) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(dptr) || !cc.cuda_mem_alloc_size_valid?(byte_size.to_u64)
  return cc.CUDA_ERROR_INVALID_HANDLE if shim_active_ctx == 0_u64
  aligned = ((byte_size.to_u64 + 255_u64) / 256_u64) * 256_u64
  cur = trusted(reason: "bump aligned CUDA device pointer") do
    p = Mem.volatile_read_u64(Mem.addr_of(G_NEXT_DPTR))
    Mem.volatile_write_u64(Mem.addr_of(G_NEXT_DPTR), p + aligned)
    p
  end
  Mem.volatile_write_u64(dptr, cur)
  cc.CUDA_SUCCESS
end

#[export("cuMemFree_v2")]
#[extern_c(no_unwind)]
pub def cu_mem_free_v2(dptr: UInt64) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_SUCCESS if dptr == 0_u64
  return cc.CUDA_ERROR_INVALID_HANDLE if shim_active_ctx == 0_u64
  cc.CUDA_SUCCESS
end

#[export("cuStreamCreate")]
#[extern_c(no_unwind)]
pub def cu_stream_create(ph_stream: RawPtr, _flags: UInt32) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(ph_stream)
  return cc.CUDA_ERROR_INVALID_HANDLE if shim_active_ctx == 0_u64
  sid = trusted(reason: "allocate next CUDA stream id") do
    s = Mem.volatile_read_u64(Mem.addr_of(G_NEXT_STREAM_ID))
    Mem.volatile_write_u64(Mem.addr_of(G_NEXT_STREAM_ID), s + 1_u64)
    s
  end
  Mem.volatile_write_u64(ph_stream, sid)
  cc.CUDA_SUCCESS
end

#[export("cuStreamDestroy_v2")]
#[extern_c(no_unwind)]
pub def cu_stream_destroy_v2(h_stream: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_HANDLE if Ffi.null?(h_stream)
  cc.CUDA_SUCCESS
end

#[export("cuStreamSynchronize")]
#[extern_c(no_unwind)]
pub def cu_stream_synchronize(_h_stream: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_HANDLE if shim_active_ctx == 0_u64
  cc.CUDA_SUCCESS
end

#[export("cuEventCreate")]
#[extern_c(no_unwind)]
pub def cu_event_create(ph_event: RawPtr, _flags: UInt32) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(ph_event)
  return cc.CUDA_ERROR_INVALID_HANDLE if shim_active_ctx == 0_u64
  eid = trusted(reason: "allocate next CUDA event id") do
    e = Mem.volatile_read_u64(Mem.addr_of(G_NEXT_EVENT_ID))
    Mem.volatile_write_u64(Mem.addr_of(G_NEXT_EVENT_ID), e + 1_u64)
    e
  end
  Mem.volatile_write_u64(ph_event, eid)
  cc.CUDA_SUCCESS
end

#[export("cuEventDestroy_v2")]
#[extern_c(no_unwind)]
pub def cu_event_destroy_v2(h_event: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_HANDLE if Ffi.null?(h_event)
  cc.CUDA_SUCCESS
end

# Resolves exported CUDA Driver API function pointers by C-string symbol name + version.
pub def resolve_cuda_proc_ptr(symbol: RawPtr, cuda_version: Int32) -> RawPtr
  return Ffi.null if Ffi.null?(symbol)
  use_v2 = cc.cuda_use_v2_symbol?(cuda_version)
  if cstr_ptr_eq?(symbol, "cuInit")
    Ffi.ptr_add(cu_init, 0)
  elsif cstr_ptr_eq?(symbol, "cuDriverGetVersion")
    Ffi.ptr_add(cu_driver_get_version, 0)
  elsif cstr_ptr_eq?(symbol, "cuDeviceGetCount")
    Ffi.ptr_add(cu_device_get_count, 0)
  elsif cstr_ptr_eq?(symbol, "cuDeviceGet")
    Ffi.ptr_add(cu_device_get, 0)
  elsif cstr_ptr_eq?(symbol, "cuDeviceTotalMem_v2")
    Ffi.ptr_add(cu_device_total_mem_v2, 0)
  elsif cstr_ptr_eq?(symbol, "cuDeviceTotalMem")
    if use_v2 then Ffi.ptr_add(cu_device_total_mem_v2, 0) else Ffi.ptr_add(cu_device_total_mem, 0) end
  elsif cstr_ptr_eq?(symbol, "cuDeviceGetAttribute")
    Ffi.ptr_add(cu_device_get_attribute, 0)
  elsif cstr_ptr_eq?(symbol, "cuDeviceComputeCapability")
    Ffi.ptr_add(cu_device_compute_capability, 0)
  elsif cstr_ptr_eq?(symbol, "cuCtxCreate") || cstr_ptr_eq?(symbol, "cuCtxCreate_v2")
    Ffi.ptr_add(cu_ctx_create_v2, 0)
  elsif cstr_ptr_eq?(symbol, "cuCtxDestroy") || cstr_ptr_eq?(symbol, "cuCtxDestroy_v2")
    Ffi.ptr_add(cu_ctx_destroy_v2, 0)
  elsif cstr_ptr_eq?(symbol, "cuCtxGetApiVersion")
    Ffi.ptr_add(cu_ctx_get_api_version, 0)
  elsif cstr_ptr_eq?(symbol, "cuCtxSynchronize")
    f_sync: Fn() -> UInt32 = cu_ctx_synchronize
    Ffi.ptr_add(f_sync, 0)
  elsif cstr_ptr_eq?(symbol, "cuMemAlloc") || cstr_ptr_eq?(symbol, "cuMemAlloc_v2")
    Ffi.ptr_add(cu_mem_alloc_v2, 0)
  elsif cstr_ptr_eq?(symbol, "cuMemFree") || cstr_ptr_eq?(symbol, "cuMemFree_v2")
    Ffi.ptr_add(cu_mem_free_v2, 0)
  elsif cstr_ptr_eq?(symbol, "cuStreamCreate")
    Ffi.ptr_add(cu_stream_create, 0)
  elsif cstr_ptr_eq?(symbol, "cuStreamDestroy") || cstr_ptr_eq?(symbol, "cuStreamDestroy_v2")
    Ffi.ptr_add(cu_stream_destroy_v2, 0)
  elsif cstr_ptr_eq?(symbol, "cuStreamSynchronize")
    Ffi.ptr_add(cu_stream_synchronize, 0)
  elsif cstr_ptr_eq?(symbol, "cuEventCreate")
    Ffi.ptr_add(cu_event_create, 0)
  elsif cstr_ptr_eq?(symbol, "cuEventDestroy") || cstr_ptr_eq?(symbol, "cuEventDestroy_v2")
    Ffi.ptr_add(cu_event_destroy_v2, 0)
  elsif cstr_ptr_eq?(symbol, "cuGetProcAddress")
    Ffi.ptr_add(cu_get_proc_address, 0)
  elsif cstr_ptr_eq?(symbol, "cuGetProcAddress_v2")
    Ffi.ptr_add(cu_get_proc_address_v2, 0)
  else
    Ffi.null
  end
end

#[export("cuGetProcAddress")]
#[extern_c(no_unwind)]
pub def cu_get_proc_address(
  symbol: RawPtr,
  pfn: RawPtr,
  cuda_version: Int32,
  _flags: UInt64
) -> UInt32
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(symbol) || Ffi.null?(pfn)
  ptr = resolve_cuda_proc_ptr(symbol, cuda_version)
  Mem.volatile_write_u64(pfn, Mem.volatile_read_u64(Mem.addr_of(ptr)))
  if Ffi.null?(ptr) then cc.CUDA_ERROR_NOT_FOUND else cc.CUDA_SUCCESS end
end

#[export("cuGetProcAddress_v2")]
#[extern_c(no_unwind)]
pub def cu_get_proc_address_v2(
  symbol: RawPtr,
  pfn: RawPtr,
  cuda_version: Int32,
  _flags: UInt64,
  symbol_status: RawPtr
) -> UInt32
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(symbol) || Ffi.null?(pfn)
  ptr = resolve_cuda_proc_ptr(symbol, cuda_version)
  Mem.volatile_write_u64(pfn, Mem.volatile_read_u64(Mem.addr_of(ptr)))
  status = if Ffi.null?(ptr) then cc.CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND else cc.CU_GET_PROC_ADDRESS_SUCCESS end
  if !Ffi.null?(symbol_status)
    Mem.volatile_write_u32(symbol_status, status.to_u32)
  end
  # Per CUDA 12 spec, cuGetProcAddress_v2 returns CUDA_SUCCESS and reports missing symbols via *symbol_status
  cc.CUDA_SUCCESS
end

# Pure symbol classifier for unit tests and dispatch routing (zero runtime dependencies).
pub def resolve_cuda_symbol_id(name: StrView, cuda_version: Int32) -> UInt32
  use_v2 = cc.cuda_use_v2_symbol?(cuda_version)
  if strview_eq?(name, "cuInit")
    1_u32
  elsif strview_eq?(name, "cuDriverGetVersion")
    2_u32
  elsif strview_eq?(name, "cuDeviceGetCount")
    3_u32
  elsif strview_eq?(name, "cuDeviceGet")
    4_u32
  elsif strview_eq?(name, "cuDeviceTotalMem_v2")
    5_u32
  elsif strview_eq?(name, "cuDeviceTotalMem")
    if use_v2 then 5_u32 else 6_u32 end
  elsif strview_eq?(name, "cuCtxCreate") || strview_eq?(name, "cuCtxCreate_v2")
    7_u32
  elsif strview_eq?(name, "cuMemAlloc") || strview_eq?(name, "cuMemAlloc_v2")
    8_u32
  elsif strview_eq?(name, "cuMemFree") || strview_eq?(name, "cuMemFree_v2")
    9_u32
  elsif strview_eq?(name, "cuLaunchKernel")
    10_u32
  elsif strview_eq?(name, "cuGetProcAddress")
    11_u32
  elsif strview_eq?(name, "cuGetProcAddress_v2")
    12_u32
  else
    0_u32
  end
end

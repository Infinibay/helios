# Helios CUDA Driver API Shim — Full 85-Export Freestanding C-ABI (`no_alloc`, 0 undefined symbols)
#
# Exports ALL 85 canonical CUDA Driver API (`libcuda.so.1` / `nvcuda.dll`) C-ABI entrypoints
# matching `helios/crates/helios-cuda-icd/src/{lib,device,context,memory,execution,proc_addr}.rs`
# plus 2 freestanding shim config/reset helpers (`helios_cuda_configure_shim`, `helios_cuda_reset_shim`),
# compiling cleanly with ZERO libc or runtime dependencies to:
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
static mut G_FREE_MEM_BYTES: UInt64 = 24696061952_u64  # 23 GiB default free
static mut G_CC_MAJOR: Int32 = 8_i32
static mut G_CC_MINOR: Int32 = 6_i32

# Context stack (depth <= 8 freestanding slots) + primary ctx state for device 0
static mut G_NEXT_CTX_ID: UInt64 = 1_u64
static mut G_CTX_STACK_DEPTH: UInt64 = 0_u64
static mut G_CTX_UNBOUND: UInt32 = 0_u32
static mut G_CTX_SLOT_0: UInt64 = 0_u64
static mut G_CTX_SLOT_1: UInt64 = 0_u64
static mut G_CTX_SLOT_2: UInt64 = 0_u64
static mut G_CTX_SLOT_3: UInt64 = 0_u64
static mut G_CTX_SLOT_4: UInt64 = 0_u64
static mut G_CTX_SLOT_5: UInt64 = 0_u64
static mut G_CTX_SLOT_6: UInt64 = 0_u64
static mut G_CTX_SLOT_7: UInt64 = 0_u64
static mut G_DEFAULT_CTX_ID: UInt64 = 0_u64
static mut G_PRIMARY_CTX_ID: UInt64 = 0_u64
static mut G_PRIMARY_CTX_REFCOUNT: UInt32 = 0_u32
static mut G_PRIMARY_CTX_FLAGS: UInt32 = 0_u32
static mut G_CTX_LIMIT_STACK: UInt64 = 1024_u64
static mut G_CTX_LIMIT_PRINTF: UInt64 = 1048576_u64
static mut G_CTX_LIMIT_MALLOC: UInt64 = 8388608_u64

# Device/module/function/stream/event handle allocators + freestanding pinned host scratch
static mut G_NEXT_DPTR: UInt64 = 0x0000_7000_0000_0000_u64
static mut G_NEXT_HOST_OFF: UInt64 = 0_u64
static mut G_HOST_SCRATCH_0: UInt64 = 0_u64
static mut G_HOST_SCRATCH_1: UInt64 = 0_u64
static mut G_HOST_SCRATCH_2: UInt64 = 0_u64
static mut G_HOST_SCRATCH_3: UInt64 = 0_u64
static mut G_NEXT_MODULE_ID: UInt64 = 1_u64
static mut G_NEXT_FUNC_ID: UInt64 = 1_u64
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

def write_cstr_buf(dst: RawPtr, max_len: Int32, text: StrView) -> UInt32
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(dst) || max_len <= 0_i32
  cap = max_len.to_i64 - 1
  n = if text.size < cap then text.size else cap end
  src_ptr = text.as_ptr
  i = 0
  while i < n
    b = Mem.volatile_read_u8(Ffi.ptr_add(src_ptr, i))
    Mem.volatile_write_u8(Ffi.ptr_add(dst, i), b)
    i += 1
  end
  Mem.volatile_write_u8(Ffi.ptr_add(dst, n), 0_u8)
  cc.CUDA_SUCCESS
end

def write_ptr_out(dst: RawPtr, val_ptr: RawPtr)
  Mem.volatile_write_u64(dst, Mem.volatile_read_u64(Mem.addr_of(val_ptr)))
end

def ptr_to_u64_raw(p: RawPtr) -> UInt64
  Mem.volatile_read_u64(Mem.addr_of(p))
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

def ctx_slot_read(idx: UInt64) -> UInt64
  trusted(reason: "read freestanding CUDA context stack slot") do
    if idx == 0_u64
      Mem.volatile_read_u64(Mem.addr_of(G_CTX_SLOT_0))
    elsif idx == 1_u64
      Mem.volatile_read_u64(Mem.addr_of(G_CTX_SLOT_1))
    elsif idx == 2_u64
      Mem.volatile_read_u64(Mem.addr_of(G_CTX_SLOT_2))
    elsif idx == 3_u64
      Mem.volatile_read_u64(Mem.addr_of(G_CTX_SLOT_3))
    elsif idx == 4_u64
      Mem.volatile_read_u64(Mem.addr_of(G_CTX_SLOT_4))
    elsif idx == 5_u64
      Mem.volatile_read_u64(Mem.addr_of(G_CTX_SLOT_5))
    elsif idx == 6_u64
      Mem.volatile_read_u64(Mem.addr_of(G_CTX_SLOT_6))
    else
      Mem.volatile_read_u64(Mem.addr_of(G_CTX_SLOT_7))
    end
  end
end

def ctx_slot_write(idx: UInt64, val: UInt64)
  trusted(reason: "write freestanding CUDA context stack slot") do
    if idx == 0_u64
      Mem.volatile_write_u64(Mem.addr_of(G_CTX_SLOT_0), val)
    elsif idx == 1_u64
      Mem.volatile_write_u64(Mem.addr_of(G_CTX_SLOT_1), val)
    elsif idx == 2_u64
      Mem.volatile_write_u64(Mem.addr_of(G_CTX_SLOT_2), val)
    elsif idx == 3_u64
      Mem.volatile_write_u64(Mem.addr_of(G_CTX_SLOT_3), val)
    elsif idx == 4_u64
      Mem.volatile_write_u64(Mem.addr_of(G_CTX_SLOT_4), val)
    elsif idx == 5_u64
      Mem.volatile_write_u64(Mem.addr_of(G_CTX_SLOT_5), val)
    elsif idx == 6_u64
      Mem.volatile_write_u64(Mem.addr_of(G_CTX_SLOT_6), val)
    else
      Mem.volatile_write_u64(Mem.addr_of(G_CTX_SLOT_7), val)
    end
  end
end

def shim_active_ctx -> UInt64
  depth = trusted(reason: "read freestanding CUDA context stack depth") do
    Mem.volatile_read_u64(Mem.addr_of(G_CTX_STACK_DEPTH))
  end
  if depth > 0_u64
    top = ctx_slot_read(depth - 1_u64)
    return top if top != 0_u64
  end
  unbound = trusted(reason: "read freestanding CUDA context unbound flag") do
    Mem.volatile_read_u32(Mem.addr_of(G_CTX_UNBOUND))
  end
  return 0_u64 if unbound != 0_u32
  trusted(reason: "read freestanding default CUDA context id") do
    Mem.volatile_read_u64(Mem.addr_of(G_DEFAULT_CTX_ID))
  end
end

def ctx_stack_push(ctx_id: UInt64) -> Bool
  return false if ctx_id == 0_u64
  depth = trusted(reason: "read freestanding context stack depth") do
    Mem.volatile_read_u64(Mem.addr_of(G_CTX_STACK_DEPTH))
  end
  return false if depth >= 8_u64
  ctx_slot_write(depth, ctx_id)
  trusted(reason: "increment freestanding context stack depth") do
    Mem.volatile_write_u64(Mem.addr_of(G_CTX_STACK_DEPTH), depth + 1_u64)
    Mem.volatile_write_u32(Mem.addr_of(G_CTX_UNBOUND), 0_u32)
  end
  true
end

def ctx_stack_pop -> UInt64
  depth = trusted(reason: "read freestanding context stack depth") do
    Mem.volatile_read_u64(Mem.addr_of(G_CTX_STACK_DEPTH))
  end
  if depth == 0_u64
    trusted(reason: "mark context explicitly unbound on empty pop") do
      Mem.volatile_write_u32(Mem.addr_of(G_CTX_UNBOUND), 1_u32)
    end
    return 0_u64
  end
  new_d = depth - 1_u64
  val = ctx_slot_read(new_d)
  ctx_slot_write(new_d, 0_u64)
  trusted(reason: "decrement freestanding context stack depth") do
    Mem.volatile_write_u64(Mem.addr_of(G_CTX_STACK_DEPTH), new_d)
    if new_d == 0_u64
      Mem.volatile_write_u32(Mem.addr_of(G_CTX_UNBOUND), 1_u32)
    end
  end
  val
end

def ctx_stack_set_current(ctx_id: UInt64)
  depth = trusted(reason: "read freestanding context stack depth") do
    Mem.volatile_read_u64(Mem.addr_of(G_CTX_STACK_DEPTH))
  end
  if ctx_id == 0_u64
    if depth > 0_u64
      new_d = depth - 1_u64
      ctx_slot_write(new_d, 0_u64)
      trusted(reason: "pop top context on cuCtxSetCurrent(NULL)") do
        Mem.volatile_write_u64(Mem.addr_of(G_CTX_STACK_DEPTH), new_d)
        Mem.volatile_write_u32(Mem.addr_of(G_CTX_UNBOUND), if new_d == 0_u64 then 1_u32 else 0_u32 end)
      end
    else
      trusted(reason: "mark context explicitly unbound on cuCtxSetCurrent(NULL)") do
        Mem.volatile_write_u32(Mem.addr_of(G_CTX_UNBOUND), 1_u32)
      end
    end
    return
  end
  if depth > 0_u64
    ctx_slot_write(depth - 1_u64, ctx_id)
  else
    ctx_slot_write(0_u64, ctx_id)
    trusted(reason: "set stack depth to 1 on cuCtxSetCurrent") do
      Mem.volatile_write_u64(Mem.addr_of(G_CTX_STACK_DEPTH), 1_u64)
    end
  end
  trusted(reason: "clear unbound flag on cuCtxSetCurrent") do
    Mem.volatile_write_u32(Mem.addr_of(G_CTX_UNBOUND), 0_u32)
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
    Mem.volatile_write_u64(Mem.addr_of(G_FREE_MEM_BYTES), total_mem_bytes)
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
    Mem.volatile_write_u64(Mem.addr_of(G_FREE_MEM_BYTES), 24696061952_u64)
    Mem.volatile_write_u32(Mem.addr_of(G_CC_MAJOR), 8_u32)
    Mem.volatile_write_u32(Mem.addr_of(G_CC_MINOR), 6_u32)
    Mem.volatile_write_u64(Mem.addr_of(G_NEXT_CTX_ID), 1_u64)
    Mem.volatile_write_u64(Mem.addr_of(G_CTX_STACK_DEPTH), 0_u64)
    Mem.volatile_write_u32(Mem.addr_of(G_CTX_UNBOUND), 0_u32)
    Mem.volatile_write_u64(Mem.addr_of(G_CTX_SLOT_0), 0_u64)
    Mem.volatile_write_u64(Mem.addr_of(G_CTX_SLOT_1), 0_u64)
    Mem.volatile_write_u64(Mem.addr_of(G_CTX_SLOT_2), 0_u64)
    Mem.volatile_write_u64(Mem.addr_of(G_CTX_SLOT_3), 0_u64)
    Mem.volatile_write_u64(Mem.addr_of(G_CTX_SLOT_4), 0_u64)
    Mem.volatile_write_u64(Mem.addr_of(G_CTX_SLOT_5), 0_u64)
    Mem.volatile_write_u64(Mem.addr_of(G_CTX_SLOT_6), 0_u64)
    Mem.volatile_write_u64(Mem.addr_of(G_CTX_SLOT_7), 0_u64)
    Mem.volatile_write_u64(Mem.addr_of(G_DEFAULT_CTX_ID), 0_u64)
    Mem.volatile_write_u64(Mem.addr_of(G_PRIMARY_CTX_ID), 0_u64)
    Mem.volatile_write_u32(Mem.addr_of(G_PRIMARY_CTX_REFCOUNT), 0_u32)
    Mem.volatile_write_u32(Mem.addr_of(G_PRIMARY_CTX_FLAGS), 0_u32)
    Mem.volatile_write_u64(Mem.addr_of(G_CTX_LIMIT_STACK), 1024_u64)
    Mem.volatile_write_u64(Mem.addr_of(G_CTX_LIMIT_PRINTF), 1048576_u64)
    Mem.volatile_write_u64(Mem.addr_of(G_CTX_LIMIT_MALLOC), 8388608_u64)
    Mem.volatile_write_u64(Mem.addr_of(G_NEXT_DPTR), 0x0000_7000_0000_0000_u64)
    Mem.volatile_write_u64(Mem.addr_of(G_NEXT_HOST_OFF), 0_u64)
    Mem.volatile_write_u64(Mem.addr_of(G_NEXT_MODULE_ID), 1_u64)
    Mem.volatile_write_u64(Mem.addr_of(G_NEXT_FUNC_ID), 1_u64)
    Mem.volatile_write_u64(Mem.addr_of(G_NEXT_STREAM_ID), 1_u64)
    Mem.volatile_write_u64(Mem.addr_of(G_NEXT_EVENT_ID), 1_u64)
  end
  cc.CUDA_SUCCESS
end

# ============================================================================
# 2. Core Init, Version & Error String Entrypoints (4 exports)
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

#[export("cuGetErrorName")]
#[extern_c(no_unwind)]
pub def cu_get_error_name(error: UInt32, p_str: RawPtr) -> UInt32
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(p_str)
  s: StrView = if error == cc.CUDA_SUCCESS
    "CUDA_SUCCESS"
  elsif error == cc.CUDA_ERROR_INVALID_VALUE
    "CUDA_ERROR_INVALID_VALUE"
  elsif error == cc.CUDA_ERROR_OUT_OF_MEMORY
    "CUDA_ERROR_OUT_OF_MEMORY"
  elsif error == cc.CUDA_ERROR_NOT_INITIALIZED
    "CUDA_ERROR_NOT_INITIALIZED"
  elsif error == cc.CUDA_ERROR_NO_DEVICE
    "CUDA_ERROR_NO_DEVICE"
  elsif error == cc.CUDA_ERROR_INVALID_DEVICE
    "CUDA_ERROR_INVALID_DEVICE"
  elsif error == cc.CUDA_ERROR_INVALID_HANDLE
    "CUDA_ERROR_INVALID_HANDLE"
  elsif error == cc.CUDA_ERROR_NOT_FOUND
    "CUDA_ERROR_NOT_FOUND"
  elsif error == cc.CUDA_ERROR_NOT_READY
    "CUDA_ERROR_NOT_READY"
  elsif error == cc.CUDA_ERROR_NOT_SUPPORTED
    "CUDA_ERROR_NOT_SUPPORTED"
  else
    "CUDA_ERROR_UNKNOWN"
  end
  write_ptr_out(p_str, s.as_ptr)
  cc.CUDA_SUCCESS
end

#[export("cuGetErrorString")]
#[extern_c(no_unwind)]
pub def cu_get_error_string(error: UInt32, p_str: RawPtr) -> UInt32
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(p_str)
  s: StrView = if error == cc.CUDA_SUCCESS
    "no error"
  elsif error == cc.CUDA_ERROR_INVALID_VALUE
    "invalid argument"
  elsif error == cc.CUDA_ERROR_OUT_OF_MEMORY
    "out of memory"
  elsif error == cc.CUDA_ERROR_NOT_INITIALIZED
    "initialization error"
  elsif error == cc.CUDA_ERROR_NO_DEVICE
    "no CUDA-capable device is detected"
  elsif error == cc.CUDA_ERROR_INVALID_DEVICE
    "invalid device ordinal"
  elsif error == cc.CUDA_ERROR_INVALID_HANDLE
    "invalid resource handle"
  elsif error == cc.CUDA_ERROR_NOT_FOUND
    "named symbol not found"
  elsif error == cc.CUDA_ERROR_NOT_READY
    "device not ready"
  elsif error == cc.CUDA_ERROR_NOT_SUPPORTED
    "operation not supported"
  else
    "unknown error"
  end
  write_ptr_out(p_str, s.as_ptr)
  cc.CUDA_SUCCESS
end

# ============================================================================
# 3. Device Enumeration & Query Entrypoints (10 exports)
# ============================================================================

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
  return cc.CUDA_ERROR_INVALID_DEVICE if !cc.cuda_device_ordinal_valid?(ordinal, shim_device_count)
  Mem.volatile_write_u32(device, ordinal.to_u32)
  cc.CUDA_SUCCESS
end

#[export("cuDeviceGetName")]
#[extern_c(no_unwind)]
pub def cu_device_get_name(name: RawPtr, len: Int32, dev: Int32) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_DEVICE if !cc.cuda_device_ordinal_valid?(dev, shim_device_count)
  write_cstr_buf(name, len, "Helios Virtual GPU (RTX A5000)")
end

#[export("cuDeviceGetUuid")]
#[extern_c(no_unwind)]
pub def cu_device_get_uuid(uuid: RawPtr, dev: Int32) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(uuid)
  return cc.CUDA_ERROR_INVALID_DEVICE if !cc.cuda_device_ordinal_valid?(dev, shim_device_count)
  i = 0
  while i < 16
    b: UInt8 = if i == 0 then 0x48_u8
    elsif i == 1 then 0x45_u8
    elsif i == 2 then 0x4C_u8
    elsif i == 3 then 0x49_u8
    elsif i == 15 then dev.to_u8
    else (0xA0_u8 + i.to_u8) end
    Mem.volatile_write_u8(Ffi.ptr_add(uuid, i), b)
    i += 1
  end
  cc.CUDA_SUCCESS
end

#[export("cuDeviceGetUuid_v2")]
#[extern_c(no_unwind)]
pub def cu_device_get_uuid_v2(uuid: RawPtr, dev: Int32) -> UInt32
  cu_device_get_uuid(uuid, dev)
end

#[export("cuDeviceGetPCIBusId")]
#[extern_c(no_unwind)]
pub def cu_device_get_pci_bus_id(pci_bus_id: RawPtr, len: Int32, dev: Int32) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_DEVICE if !cc.cuda_device_ordinal_valid?(dev, shim_device_count)
  write_cstr_buf(pci_bus_id, len, "0000:00:04.0")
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
  elsif attrib == 10_i32 # WARP_SIZE
    32_i32
  elsif attrib == 16_i32 # MULTIPROCESSOR_COUNT
    64_i32
  else
    return cc.CUDA_ERROR_INVALID_VALUE
  end
  Mem.volatile_write_u32(pi, val.to_u32)
  cc.CUDA_SUCCESS
end

# ============================================================================
# 4. Context Stack, Limits & Primary Context Entrypoints (24 exports)
# ============================================================================

#[export("cuCtxCreate_v2")]
#[extern_c(no_unwind)]
pub def cu_ctx_create_v2(pctx: RawPtr, _flags: UInt32, dev: Int32) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(pctx)
  return cc.CUDA_ERROR_INVALID_DEVICE if !cc.cuda_device_ordinal_valid?(dev, shim_device_count)
  ctx_id = trusted(reason: "allocate next CUDA context id") do
    cur = Mem.volatile_read_u64(Mem.addr_of(G_NEXT_CTX_ID))
    Mem.volatile_write_u64(Mem.addr_of(G_NEXT_CTX_ID), cur + 1_u64)
    Mem.volatile_write_u64(Mem.addr_of(G_DEFAULT_CTX_ID), cur)
    cur
  end
  _ = ctx_stack_push(ctx_id)
  Mem.volatile_write_u64(pctx, ctx_id)
  cc.CUDA_SUCCESS
end

#[export("cuCtxCreate")]
#[extern_c(no_unwind)]
pub def cu_ctx_create(pctx: RawPtr, flags: UInt32, dev: Int32) -> UInt32
  cu_ctx_create_v2(pctx, flags, dev)
end

#[export("cuCtxDestroy_v2")]
#[extern_c(no_unwind)]
pub def cu_ctx_destroy_v2(ctx: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_HANDLE if Ffi.null?(ctx)
  ctx_id = ptr_to_u64_raw(ctx)
  if shim_active_ctx == ctx_id
    _ = ctx_stack_pop
  end
  trusted(reason: "clear default context id if destroyed") do
    if Mem.volatile_read_u64(Mem.addr_of(G_DEFAULT_CTX_ID)) == ctx_id
      Mem.volatile_write_u64(Mem.addr_of(G_DEFAULT_CTX_ID), 0_u64)
    end
  end
  cc.CUDA_SUCCESS
end

#[export("cuCtxDestroy")]
#[extern_c(no_unwind)]
pub def cu_ctx_destroy(ctx: RawPtr) -> UInt32
  cu_ctx_destroy_v2(ctx)
end

#[export("cuCtxSetCurrent")]
#[extern_c(no_unwind)]
pub def cu_ctx_set_current(ctx: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  ctx_stack_set_current(ptr_to_u64_raw(ctx))
  cc.CUDA_SUCCESS
end

#[export("cuCtxGetCurrent")]
#[extern_c(no_unwind)]
pub def cu_ctx_get_current(pctx: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(pctx)
  Mem.volatile_write_u64(pctx, shim_active_ctx)
  cc.CUDA_SUCCESS
end

#[export("cuCtxPushCurrent_v2")]
#[extern_c(no_unwind)]
pub def cu_ctx_push_current_v2(ctx: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_HANDLE if Ffi.null?(ctx)
  if ctx_stack_push(ptr_to_u64_raw(ctx)) then cc.CUDA_SUCCESS else cc.CUDA_ERROR_OUT_OF_MEMORY end
end

#[export("cuCtxPushCurrent")]
#[extern_c(no_unwind)]
pub def cu_ctx_push_current(ctx: RawPtr) -> UInt32
  cu_ctx_push_current_v2(ctx)
end

#[export("cuCtxPopCurrent_v2")]
#[extern_c(no_unwind)]
pub def cu_ctx_pop_current_v2(pctx: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  popped = ctx_stack_pop
  if !Ffi.null?(pctx)
    Mem.volatile_write_u64(pctx, popped)
  end
  cc.CUDA_SUCCESS
end

#[export("cuCtxPopCurrent")]
#[extern_c(no_unwind)]
pub def cu_ctx_pop_current(pctx: RawPtr) -> UInt32
  cu_ctx_pop_current_v2(pctx)
end

#[export("cuCtxGetDevice")]
#[extern_c(no_unwind)]
pub def cu_ctx_get_device(device: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(device)
  return cc.CUDA_ERROR_INVALID_HANDLE if shim_active_ctx == 0_u64
  Mem.volatile_write_u32(device, 0_u32)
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

#[export("cuCtxGetLimit")]
#[extern_c(no_unwind)]
pub def cu_ctx_get_limit(pvalue: RawPtr, limit: UInt32) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(pvalue)
  return cc.CUDA_ERROR_INVALID_HANDLE if shim_active_ctx == 0_u64
  val = trusted(reason: "read CUDA context limit value") do
    if limit == 0_u32
      Mem.volatile_read_u64(Mem.addr_of(G_CTX_LIMIT_STACK))
    elsif limit == 1_u32
      Mem.volatile_read_u64(Mem.addr_of(G_CTX_LIMIT_PRINTF))
    elsif limit == 2_u32
      Mem.volatile_read_u64(Mem.addr_of(G_CTX_LIMIT_MALLOC))
    else
      0_u64
    end
  end
  return cc.CUDA_ERROR_INVALID_VALUE if limit > 2_u32
  Mem.volatile_write_u64(pvalue, val)
  cc.CUDA_SUCCESS
end

#[export("cuCtxSetLimit")]
#[extern_c(no_unwind)]
pub def cu_ctx_set_limit(limit: UInt32, value: Size) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_HANDLE if shim_active_ctx == 0_u64
  return cc.CUDA_ERROR_INVALID_VALUE if limit > 2_u32
  trusted(reason: "write CUDA context limit value") do
    if limit == 0_u32
      Mem.volatile_write_u64(Mem.addr_of(G_CTX_LIMIT_STACK), value.to_u64)
    elsif limit == 1_u32
      Mem.volatile_write_u64(Mem.addr_of(G_CTX_LIMIT_PRINTF), value.to_u64)
    else
      Mem.volatile_write_u64(Mem.addr_of(G_CTX_LIMIT_MALLOC), value.to_u64)
    end
  end
  cc.CUDA_SUCCESS
end

#[export("cuCtxGetStreamPriorityRange")]
#[extern_c(no_unwind)]
pub def cu_ctx_get_stream_priority_range(least_priority: RawPtr, greatest_priority: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_HANDLE if shim_active_ctx == 0_u64
  if !Ffi.null?(least_priority)
    Mem.volatile_write_u32(least_priority, 0_u32)
  end
  if !Ffi.null?(greatest_priority)
    g: Int32 = -5_i32
    Mem.volatile_write_u32(greatest_priority, g.to_u32)
  end
  cc.CUDA_SUCCESS
end

#[export("cuCtxSynchronize")]
#[extern_c(no_unwind)]
pub def cu_ctx_synchronize -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_HANDLE if shim_active_ctx == 0_u64
  cc.CUDA_SUCCESS
end

#[export("cuDevicePrimaryCtxRetain")]
#[extern_c(no_unwind)]
pub def cu_device_primary_ctx_retain(pctx: RawPtr, dev: Int32) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(pctx)
  return cc.CUDA_ERROR_INVALID_DEVICE if !cc.cuda_device_ordinal_valid?(dev, shim_device_count)
  ctx_id = trusted(reason: "retain freestanding CUDA primary context") do
    rc = Mem.volatile_read_u32(Mem.addr_of(G_PRIMARY_CTX_REFCOUNT))
    if rc == 0_u32
      nid = Mem.volatile_read_u64(Mem.addr_of(G_NEXT_CTX_ID))
      Mem.volatile_write_u64(Mem.addr_of(G_NEXT_CTX_ID), nid + 1_u64)
      Mem.volatile_write_u64(Mem.addr_of(G_PRIMARY_CTX_ID), nid)
      Mem.volatile_write_u32(Mem.addr_of(G_PRIMARY_CTX_REFCOUNT), 1_u32)
      Mem.volatile_write_u64(Mem.addr_of(G_DEFAULT_CTX_ID), nid)
      nid
    else
      Mem.volatile_write_u32(Mem.addr_of(G_PRIMARY_CTX_REFCOUNT), rc + 1_u32)
      Mem.volatile_read_u64(Mem.addr_of(G_PRIMARY_CTX_ID))
    end
  end
  Mem.volatile_write_u64(pctx, ctx_id)
  cc.CUDA_SUCCESS
end

#[export("cuDevicePrimaryCtxRelease_v2")]
#[extern_c(no_unwind)]
pub def cu_device_primary_ctx_release_v2(dev: Int32) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_DEVICE if !cc.cuda_device_ordinal_valid?(dev, shim_device_count)
  trusted(reason: "release freestanding CUDA primary context refcount") do
    rc = Mem.volatile_read_u32(Mem.addr_of(G_PRIMARY_CTX_REFCOUNT))
    if rc <= 1_u32
      Mem.volatile_write_u32(Mem.addr_of(G_PRIMARY_CTX_REFCOUNT), 0_u32)
      Mem.volatile_write_u64(Mem.addr_of(G_PRIMARY_CTX_ID), 0_u64)
    else
      Mem.volatile_write_u32(Mem.addr_of(G_PRIMARY_CTX_REFCOUNT), rc - 1_u32)
    end
  end
  cc.CUDA_SUCCESS
end

#[export("cuDevicePrimaryCtxRelease")]
#[extern_c(no_unwind)]
pub def cu_device_primary_ctx_release(dev: Int32) -> UInt32
  cu_device_primary_ctx_release_v2(dev)
end

#[export("cuDevicePrimaryCtxGetState")]
#[extern_c(no_unwind)]
pub def cu_device_primary_ctx_get_state(dev: Int32, flags: RawPtr, active: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_DEVICE if !cc.cuda_device_ordinal_valid?(dev, shim_device_count)
  fl = trusted(reason: "read primary ctx flags") do Mem.volatile_read_u32(Mem.addr_of(G_PRIMARY_CTX_FLAGS)) end
  rc = trusted(reason: "read primary ctx refcount") do Mem.volatile_read_u32(Mem.addr_of(G_PRIMARY_CTX_REFCOUNT)) end
  if !Ffi.null?(flags)
    Mem.volatile_write_u32(flags, fl)
  end
  if !Ffi.null?(active)
    Mem.volatile_write_u32(active, if rc > 0_u32 then 1_u32 else 0_u32 end)
  end
  cc.CUDA_SUCCESS
end

#[export("cuDevicePrimaryCtxSetFlags_v2")]
#[extern_c(no_unwind)]
pub def cu_device_primary_ctx_set_flags_v2(dev: Int32, flags: UInt32) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_DEVICE if !cc.cuda_device_ordinal_valid?(dev, shim_device_count)
  trusted(reason: "write primary ctx flags") do
    Mem.volatile_write_u32(Mem.addr_of(G_PRIMARY_CTX_FLAGS), flags)
  end
  cc.CUDA_SUCCESS
end

#[export("cuDevicePrimaryCtxSetFlags")]
#[extern_c(no_unwind)]
pub def cu_device_primary_ctx_set_flags(dev: Int32, flags: UInt32) -> UInt32
  cu_device_primary_ctx_set_flags_v2(dev, flags)
end

#[export("cuDevicePrimaryCtxReset_v2")]
#[extern_c(no_unwind)]
pub def cu_device_primary_ctx_reset_v2(dev: Int32) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_DEVICE if !cc.cuda_device_ordinal_valid?(dev, shim_device_count)
  trusted(reason: "reset freestanding primary context") do
    Mem.volatile_write_u32(Mem.addr_of(G_PRIMARY_CTX_REFCOUNT), 0_u32)
    Mem.volatile_write_u64(Mem.addr_of(G_PRIMARY_CTX_ID), 0_u64)
  end
  cc.CUDA_SUCCESS
end

#[export("cuDevicePrimaryCtxReset")]
#[extern_c(no_unwind)]
pub def cu_device_primary_ctx_reset(dev: Int32) -> UInt32
  cu_device_primary_ctx_reset_v2(dev)
end

# ============================================================================
# 5. Memory Allocation, Transfer, Memset & MemInfo Entrypoints (26 exports)
# ============================================================================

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

#[export("cuMemAlloc")]
#[extern_c(no_unwind)]
pub def cu_mem_alloc(dptr: RawPtr, byte_size: UInt32) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(dptr) || !cc.cuda_mem_alloc_size_valid?(byte_size.to_u64)
  return cc.CUDA_ERROR_INVALID_HANDLE if shim_active_ctx == 0_u64
  aligned = ((byte_size.to_u64 + 255_u64) / 256_u64) * 256_u64
  cur = trusted(reason: "bump aligned v1 CUDA device pointer") do
    p = Mem.volatile_read_u64(Mem.addr_of(G_NEXT_DPTR))
    Mem.volatile_write_u64(Mem.addr_of(G_NEXT_DPTR), p + aligned)
    p
  end
  Mem.volatile_write_u32(dptr, cur.to_u32)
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

#[export("cuMemFree")]
#[extern_c(no_unwind)]
pub def cu_mem_free(dptr: UInt32) -> UInt32
  cu_mem_free_v2(dptr.to_u64)
end

#[export("cuMemAllocHost_v2")]
#[extern_c(no_unwind)]
pub def cu_mem_alloc_host_v2(pp: RawPtr, byte_size: Size) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(pp) || !cc.cuda_mem_alloc_size_valid?(byte_size.to_u64)
  return cc.CUDA_ERROR_INVALID_HANDLE if shim_active_ctx == 0_u64
  slot = trusted(reason: "select freestanding static host scratch slot") do
    off = Mem.volatile_read_u64(Mem.addr_of(G_NEXT_HOST_OFF))
    Mem.volatile_write_u64(Mem.addr_of(G_NEXT_HOST_OFF), (off + 1_u64) & 3_u64)
    if off == 0_u64
      Mem.addr_of(G_HOST_SCRATCH_0)
    elsif off == 1_u64
      Mem.addr_of(G_HOST_SCRATCH_1)
    elsif off == 2_u64
      Mem.addr_of(G_HOST_SCRATCH_2)
    else
      Mem.addr_of(G_HOST_SCRATCH_3)
    end
  end
  write_ptr_out(pp, slot)
  cc.CUDA_SUCCESS
end

#[export("cuMemAllocHost")]
#[extern_c(no_unwind)]
pub def cu_mem_alloc_host(pp: RawPtr, byte_size: UInt32) -> UInt32
  cu_mem_alloc_host_v2(pp, byte_size.to_size)
end

#[export("cuMemHostAlloc")]
#[extern_c(no_unwind)]
pub def cu_mem_host_alloc(pp: RawPtr, byte_size: Size, _flags: UInt32) -> UInt32
  cu_mem_alloc_host_v2(pp, byte_size)
end

#[export("cuMemFreeHost")]
#[extern_c(no_unwind)]
pub def cu_mem_free_host(_p: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  cc.CUDA_SUCCESS
end

#[export("cuMemcpyHtoD_v2")]
#[extern_c(no_unwind)]
pub def cu_memcpy_htod_v2(dst_device: UInt64, src_host: RawPtr, byte_count: Size) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_HANDLE if shim_active_ctx == 0_u64
  return cc.CUDA_SUCCESS if byte_count == 0_u64
  return cc.CUDA_ERROR_INVALID_VALUE if dst_device == 0_u64 || Ffi.null?(src_host)
  cc.CUDA_SUCCESS
end

#[export("cuMemcpyHtoD")]
#[extern_c(no_unwind)]
pub def cu_memcpy_htod(dst_device: UInt32, src_host: RawPtr, byte_count: UInt32) -> UInt32
  cu_memcpy_htod_v2(dst_device.to_u64, src_host, byte_count.to_size)
end

#[export("cuMemcpyHtoDAsync_v2")]
#[extern_c(no_unwind)]
pub def cu_memcpy_htod_async_v2(dst_device: UInt64, src_host: RawPtr, byte_count: Size, _h_stream: RawPtr) -> UInt32
  cu_memcpy_htod_v2(dst_device, src_host, byte_count)
end

#[export("cuMemcpyHtoDAsync")]
#[extern_c(no_unwind)]
pub def cu_memcpy_htod_async(dst_device: UInt32, src_host: RawPtr, byte_count: UInt32, h_stream: RawPtr) -> UInt32
  cu_memcpy_htod_async_v2(dst_device.to_u64, src_host, byte_count.to_size, h_stream)
end

#[export("cuMemcpyDtoH_v2")]
#[extern_c(no_unwind)]
pub def cu_memcpy_dtoh_v2(dst_host: RawPtr, src_device: UInt64, byte_count: Size) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_HANDLE if shim_active_ctx == 0_u64
  return cc.CUDA_SUCCESS if byte_count == 0_u64
  return cc.CUDA_ERROR_INVALID_VALUE if src_device == 0_u64 || Ffi.null?(dst_host)
  cc.CUDA_SUCCESS
end

#[export("cuMemcpyDtoH")]
#[extern_c(no_unwind)]
pub def cu_memcpy_dtoh(dst_host: RawPtr, src_device: UInt32, byte_count: UInt32) -> UInt32
  cu_memcpy_dtoh_v2(dst_host, src_device.to_u64, byte_count.to_size)
end

#[export("cuMemcpyDtoHAsync_v2")]
#[extern_c(no_unwind)]
pub def cu_memcpy_dtoh_async_v2(dst_host: RawPtr, src_device: UInt64, byte_count: Size, _h_stream: RawPtr) -> UInt32
  cu_memcpy_dtoh_v2(dst_host, src_device, byte_count)
end

#[export("cuMemcpyDtoHAsync")]
#[extern_c(no_unwind)]
pub def cu_memcpy_dtoh_async(dst_host: RawPtr, src_device: UInt32, byte_count: UInt32, h_stream: RawPtr) -> UInt32
  cu_memcpy_dtoh_async_v2(dst_host, src_device.to_u64, byte_count.to_size, h_stream)
end

#[export("cuMemcpyDtoD_v2")]
#[extern_c(no_unwind)]
pub def cu_memcpy_dtod_v2(dst_device: UInt64, src_device: UInt64, byte_count: Size) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_HANDLE if shim_active_ctx == 0_u64
  return cc.CUDA_SUCCESS if byte_count == 0_u64
  return cc.CUDA_ERROR_INVALID_VALUE if dst_device == 0_u64 || src_device == 0_u64
  cc.CUDA_SUCCESS
end

#[export("cuMemcpyDtoD")]
#[extern_c(no_unwind)]
pub def cu_memcpy_dtod(dst_device: UInt32, src_device: UInt32, byte_count: UInt32) -> UInt32
  cu_memcpy_dtod_v2(dst_device.to_u64, src_device.to_u64, byte_count.to_size)
end

#[export("cuMemcpyDtoDAsync_v2")]
#[extern_c(no_unwind)]
pub def cu_memcpy_dtod_async_v2(dst_device: UInt64, src_device: UInt64, byte_count: Size, _h_stream: RawPtr) -> UInt32
  cu_memcpy_dtod_v2(dst_device, src_device, byte_count)
end

#[export("cuMemcpyDtoDAsync")]
#[extern_c(no_unwind)]
pub def cu_memcpy_dtod_async(dst_device: UInt32, src_device: UInt32, byte_count: UInt32, h_stream: RawPtr) -> UInt32
  cu_memcpy_dtod_async_v2(dst_device.to_u64, src_device.to_u64, byte_count.to_size, h_stream)
end

#[export("cuMemsetD8_v2")]
#[extern_c(no_unwind)]
pub def cu_memset_d8_v2(dst_device: UInt64, _uc: UInt8, n: Size) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_HANDLE if shim_active_ctx == 0_u64
  return cc.CUDA_SUCCESS if n == 0_u64
  return cc.CUDA_ERROR_INVALID_VALUE if dst_device == 0_u64
  cc.CUDA_SUCCESS
end

#[export("cuMemsetD8")]
#[extern_c(no_unwind)]
pub def cu_memset_d8(dst_device: UInt32, uc: UInt8, n: UInt32) -> UInt32
  cu_memset_d8_v2(dst_device.to_u64, uc, n.to_size)
end

#[export("cuMemsetD32_v2")]
#[extern_c(no_unwind)]
pub def cu_memset_d32_v2(dst_device: UInt64, _ui: UInt32, n: Size) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_HANDLE if shim_active_ctx == 0_u64
  return cc.CUDA_SUCCESS if n == 0_u64
  return cc.CUDA_ERROR_INVALID_VALUE if dst_device == 0_u64 || (dst_device & 3_u64) != 0_u64
  cc.CUDA_SUCCESS
end

#[export("cuMemsetD32")]
#[extern_c(no_unwind)]
pub def cu_memset_d32(dst_device: UInt32, ui: UInt32, n: UInt32) -> UInt32
  cu_memset_d32_v2(dst_device.to_u64, ui, n.to_size)
end

#[export("cuMemGetInfo_v2")]
#[extern_c(no_unwind)]
pub def cu_mem_get_info_v2(free: RawPtr, total: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_HANDLE if shim_active_ctx == 0_u64
  f_val = trusted(reason: "read free VRAM bytes") do Mem.volatile_read_u64(Mem.addr_of(G_FREE_MEM_BYTES)) end
  t_val = trusted(reason: "read total VRAM bytes") do Mem.volatile_read_u64(Mem.addr_of(G_TOTAL_MEM_BYTES)) end
  if !Ffi.null?(free)
    Mem.volatile_write_u64(free, f_val)
  end
  if !Ffi.null?(total)
    Mem.volatile_write_u64(total, t_val)
  end
  cc.CUDA_SUCCESS
end

#[export("cuMemGetInfo")]
#[extern_c(no_unwind)]
pub def cu_mem_get_info(free: RawPtr, total: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_HANDLE if shim_active_ctx == 0_u64
  f_val = trusted(reason: "read free VRAM bytes") do Mem.volatile_read_u64(Mem.addr_of(G_FREE_MEM_BYTES)) end
  t_val = trusted(reason: "read total VRAM bytes") do Mem.volatile_read_u64(Mem.addr_of(G_TOTAL_MEM_BYTES)) end
  if !Ffi.null?(free)
    cf = if f_val > 0xFFFFFFFF_u64 then 0xFFFFFFFF_u32 else f_val.to_u32 end
    Mem.volatile_write_u32(free, cf)
  end
  if !Ffi.null?(total)
    ct = if t_val > 0xFFFFFFFF_u64 then 0xFFFFFFFF_u32 else t_val.to_u32 end
    Mem.volatile_write_u32(total, ct)
  end
  cc.CUDA_SUCCESS
end

# ============================================================================
# 6. Module, Function, Kernel Launch, Stream & Event Entrypoints (19 exports)
# ============================================================================

#[export("cuModuleLoadData")]
#[extern_c(no_unwind)]
pub def cu_module_load_data(module_out: RawPtr, image: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(module_out) || Ffi.null?(image)
  return cc.CUDA_ERROR_INVALID_HANDLE if shim_active_ctx == 0_u64
  mid = trusted(reason: "allocate next CUDA module id") do
    m = Mem.volatile_read_u64(Mem.addr_of(G_NEXT_MODULE_ID))
    Mem.volatile_write_u64(Mem.addr_of(G_NEXT_MODULE_ID), m + 1_u64)
    m
  end
  Mem.volatile_write_u64(module_out, mid)
  cc.CUDA_SUCCESS
end

#[export("cuModuleLoadDataEx")]
#[extern_c(no_unwind)]
pub def cu_module_load_data_ex(
  module_out: RawPtr,
  image: RawPtr,
  _num_options: UInt32,
  _options: RawPtr,
  _option_values: RawPtr
) -> UInt32
  cu_module_load_data(module_out, image)
end

#[export("cuModuleLoadFatBinary")]
#[extern_c(no_unwind)]
pub def cu_module_load_fat_binary(module_out: RawPtr, fat_cubin: RawPtr) -> UInt32
  cu_module_load_data(module_out, fat_cubin)
end

#[export("cuModuleUnload")]
#[extern_c(no_unwind)]
pub def cu_module_unload(hmod: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_HANDLE if Ffi.null?(hmod) || shim_active_ctx == 0_u64
  cc.CUDA_SUCCESS
end

#[export("cuModuleGetFunction")]
#[extern_c(no_unwind)]
pub def cu_module_get_function(hfunc: RawPtr, hmod: RawPtr, name: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(hfunc) || Ffi.null?(name)
  return cc.CUDA_ERROR_INVALID_HANDLE if Ffi.null?(hmod) || shim_active_ctx == 0_u64
  fid = trusted(reason: "allocate next CUDA function id") do
    f = Mem.volatile_read_u64(Mem.addr_of(G_NEXT_FUNC_ID))
    Mem.volatile_write_u64(Mem.addr_of(G_NEXT_FUNC_ID), f + 1_u64)
    f
  end
  Mem.volatile_write_u64(hfunc, fid)
  cc.CUDA_SUCCESS
end

#[export("cuLaunchKernel")]
#[extern_c(no_unwind)]
pub def cu_launch_kernel(
  f: RawPtr,
  grid_dim_x: UInt32,
  grid_dim_y: UInt32,
  grid_dim_z: UInt32,
  block_dim_x: UInt32,
  block_dim_y: UInt32,
  block_dim_z: UInt32,
  shared_mem_bytes: UInt32,
  _h_stream: RawPtr,
  _kernel_params: RawPtr,
  _extra: RawPtr
) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_HANDLE if Ffi.null?(f) || shim_active_ctx == 0_u64
  gx = grid_dim_x.to_u64; gy = grid_dim_y.to_u64; gz = grid_dim_z.to_u64
  bx = block_dim_x.to_u64; by = block_dim_y.to_u64; bz = block_dim_z.to_u64
  return cc.CUDA_ERROR_INVALID_VALUE if gx > 2147483647_u64 || gy > 65535_u64 || gz > 65535_u64
  return cc.CUDA_ERROR_INVALID_VALUE if bx > 1024_u64 || by > 1024_u64 || bz > 64_u64
  if !cc.cuda_grid_launch_dims_valid?(gx, gy, gz, bx, by, bz, shared_mem_bytes.to_u64)
    return cc.CUDA_ERROR_INVALID_VALUE
  end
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

#[export("cuStreamDestroy")]
#[extern_c(no_unwind)]
pub def cu_stream_destroy(h_stream: RawPtr) -> UInt32
  cu_stream_destroy_v2(h_stream)
end

#[export("cuStreamSynchronize")]
#[extern_c(no_unwind)]
pub def cu_stream_synchronize(_h_stream: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_HANDLE if shim_active_ctx == 0_u64
  cc.CUDA_SUCCESS
end

#[export("cuStreamWaitEvent")]
#[extern_c(no_unwind)]
pub def cu_stream_wait_event(_h_stream: RawPtr, h_event: RawPtr, _flags: UInt32) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_HANDLE if Ffi.null?(h_event) || shim_active_ctx == 0_u64
  cc.CUDA_SUCCESS
end

#[export("cuStreamQuery")]
#[extern_c(no_unwind)]
pub def cu_stream_query(_h_stream: RawPtr) -> UInt32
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

#[export("cuEventDestroy")]
#[extern_c(no_unwind)]
pub def cu_event_destroy(h_event: RawPtr) -> UInt32
  cu_event_destroy_v2(h_event)
end

#[export("cuEventRecord")]
#[extern_c(no_unwind)]
pub def cu_event_record(h_event: RawPtr, _h_stream: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_HANDLE if Ffi.null?(h_event) || shim_active_ctx == 0_u64
  cc.CUDA_SUCCESS
end

#[export("cuEventSynchronize")]
#[extern_c(no_unwind)]
pub def cu_event_synchronize(h_event: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_HANDLE if Ffi.null?(h_event) || shim_active_ctx == 0_u64
  cc.CUDA_SUCCESS
end

#[export("cuEventQuery")]
#[extern_c(no_unwind)]
pub def cu_event_query(h_event: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_HANDLE if Ffi.null?(h_event) || shim_active_ctx == 0_u64
  cc.CUDA_SUCCESS
end

#[export("cuEventElapsedTime")]
#[extern_c(no_unwind)]
pub def cu_event_elapsed_time(p_milliseconds: RawPtr, h_start: RawPtr, h_end: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !shim_initialized?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(p_milliseconds)
  return cc.CUDA_ERROR_INVALID_HANDLE if Ffi.null?(h_start) || Ffi.null?(h_end) || shim_active_ctx == 0_u64
  Mem.volatile_write_u32(p_milliseconds, 0_u32) # 0.0f IEEE-754
  cc.CUDA_SUCCESS
end

# ============================================================================
# 7. Complete 85-Symbol Dynamic Proc-Address Resolver (`cuGetProcAddress*`, 2 exports)
# ============================================================================

def resolve_proc_core_dev_ctx(symbol: RawPtr, use_v2: Bool) -> RawPtr
  if cstr_ptr_eq?(symbol, "cuInit")
    Ffi.ptr_add(cu_init, 0)
  elsif cstr_ptr_eq?(symbol, "cuDriverGetVersion")
    Ffi.ptr_add(cu_driver_get_version, 0)
  elsif cstr_ptr_eq?(symbol, "cuGetErrorName")
    Ffi.ptr_add(cu_get_error_name, 0)
  elsif cstr_ptr_eq?(symbol, "cuGetErrorString")
    Ffi.ptr_add(cu_get_error_string, 0)
  elsif cstr_ptr_eq?(symbol, "cuDeviceGetCount")
    Ffi.ptr_add(cu_device_get_count, 0)
  elsif cstr_ptr_eq?(symbol, "cuDeviceGet")
    Ffi.ptr_add(cu_device_get, 0)
  elsif cstr_ptr_eq?(symbol, "cuDeviceGetName")
    Ffi.ptr_add(cu_device_get_name, 0)
  elsif cstr_ptr_eq?(symbol, "cuDeviceGetUuid_v2")
    Ffi.ptr_add(cu_device_get_uuid_v2, 0)
  elsif cstr_ptr_eq?(symbol, "cuDeviceGetUuid")
    if use_v2 then Ffi.ptr_add(cu_device_get_uuid_v2, 0) else Ffi.ptr_add(cu_device_get_uuid, 0) end
  elsif cstr_ptr_eq?(symbol, "cuDeviceGetPCIBusId")
    Ffi.ptr_add(cu_device_get_pci_bus_id, 0)
  elsif cstr_ptr_eq?(symbol, "cuDeviceComputeCapability")
    Ffi.ptr_add(cu_device_compute_capability, 0)
  elsif cstr_ptr_eq?(symbol, "cuDeviceTotalMem_v2")
    Ffi.ptr_add(cu_device_total_mem_v2, 0)
  elsif cstr_ptr_eq?(symbol, "cuDeviceTotalMem")
    if use_v2 then Ffi.ptr_add(cu_device_total_mem_v2, 0) else Ffi.ptr_add(cu_device_total_mem, 0) end
  elsif cstr_ptr_eq?(symbol, "cuDeviceGetAttribute")
    Ffi.ptr_add(cu_device_get_attribute, 0)
  elsif cstr_ptr_eq?(symbol, "cuCtxCreate_v2")
    Ffi.ptr_add(cu_ctx_create_v2, 0)
  elsif cstr_ptr_eq?(symbol, "cuCtxCreate")
    if use_v2 then Ffi.ptr_add(cu_ctx_create_v2, 0) else Ffi.ptr_add(cu_ctx_create, 0) end
  elsif cstr_ptr_eq?(symbol, "cuCtxDestroy_v2")
    Ffi.ptr_add(cu_ctx_destroy_v2, 0)
  elsif cstr_ptr_eq?(symbol, "cuCtxDestroy")
    if use_v2 then Ffi.ptr_add(cu_ctx_destroy_v2, 0) else Ffi.ptr_add(cu_ctx_destroy, 0) end
  elsif cstr_ptr_eq?(symbol, "cuCtxSetCurrent")
    Ffi.ptr_add(cu_ctx_set_current, 0)
  elsif cstr_ptr_eq?(symbol, "cuCtxGetCurrent")
    Ffi.ptr_add(cu_ctx_get_current, 0)
  elsif cstr_ptr_eq?(symbol, "cuCtxPushCurrent_v2")
    Ffi.ptr_add(cu_ctx_push_current_v2, 0)
  elsif cstr_ptr_eq?(symbol, "cuCtxPushCurrent")
    if use_v2 then Ffi.ptr_add(cu_ctx_push_current_v2, 0) else Ffi.ptr_add(cu_ctx_push_current, 0) end
  elsif cstr_ptr_eq?(symbol, "cuCtxPopCurrent_v2")
    Ffi.ptr_add(cu_ctx_pop_current_v2, 0)
  elsif cstr_ptr_eq?(symbol, "cuCtxPopCurrent")
    if use_v2 then Ffi.ptr_add(cu_ctx_pop_current_v2, 0) else Ffi.ptr_add(cu_ctx_pop_current, 0) end
  elsif cstr_ptr_eq?(symbol, "cuCtxGetDevice")
    Ffi.ptr_add(cu_ctx_get_device, 0)
  elsif cstr_ptr_eq?(symbol, "cuCtxGetApiVersion")
    Ffi.ptr_add(cu_ctx_get_api_version, 0)
  elsif cstr_ptr_eq?(symbol, "cuCtxGetLimit")
    Ffi.ptr_add(cu_ctx_get_limit, 0)
  elsif cstr_ptr_eq?(symbol, "cuCtxSetLimit")
    Ffi.ptr_add(cu_ctx_set_limit, 0)
  elsif cstr_ptr_eq?(symbol, "cuCtxGetStreamPriorityRange")
    Ffi.ptr_add(cu_ctx_get_stream_priority_range, 0)
  elsif cstr_ptr_eq?(symbol, "cuCtxSynchronize")
    f_sync: Fn() -> UInt32 = cu_ctx_synchronize
    Ffi.ptr_add(f_sync, 0)
  elsif cstr_ptr_eq?(symbol, "cuDevicePrimaryCtxRetain")
    Ffi.ptr_add(cu_device_primary_ctx_retain, 0)
  elsif cstr_ptr_eq?(symbol, "cuDevicePrimaryCtxRelease_v2")
    Ffi.ptr_add(cu_device_primary_ctx_release_v2, 0)
  elsif cstr_ptr_eq?(symbol, "cuDevicePrimaryCtxRelease")
    if use_v2 then Ffi.ptr_add(cu_device_primary_ctx_release_v2, 0) else Ffi.ptr_add(cu_device_primary_ctx_release, 0) end
  elsif cstr_ptr_eq?(symbol, "cuDevicePrimaryCtxGetState")
    Ffi.ptr_add(cu_device_primary_ctx_get_state, 0)
  elsif cstr_ptr_eq?(symbol, "cuDevicePrimaryCtxSetFlags_v2")
    Ffi.ptr_add(cu_device_primary_ctx_set_flags_v2, 0)
  elsif cstr_ptr_eq?(symbol, "cuDevicePrimaryCtxSetFlags")
    if use_v2 then Ffi.ptr_add(cu_device_primary_ctx_set_flags_v2, 0) else Ffi.ptr_add(cu_device_primary_ctx_set_flags, 0) end
  elsif cstr_ptr_eq?(symbol, "cuDevicePrimaryCtxReset_v2")
    Ffi.ptr_add(cu_device_primary_ctx_reset_v2, 0)
  elsif cstr_ptr_eq?(symbol, "cuDevicePrimaryCtxReset")
    if use_v2 then Ffi.ptr_add(cu_device_primary_ctx_reset_v2, 0) else Ffi.ptr_add(cu_device_primary_ctx_reset, 0) end
  else
    Ffi.null
  end
end

def resolve_proc_mem(symbol: RawPtr, use_v2: Bool) -> RawPtr
  if cstr_ptr_eq?(symbol, "cuMemAlloc_v2")
    Ffi.ptr_add(cu_mem_alloc_v2, 0)
  elsif cstr_ptr_eq?(symbol, "cuMemAlloc")
    if use_v2 then Ffi.ptr_add(cu_mem_alloc_v2, 0) else Ffi.ptr_add(cu_mem_alloc, 0) end
  elsif cstr_ptr_eq?(symbol, "cuMemFree_v2")
    Ffi.ptr_add(cu_mem_free_v2, 0)
  elsif cstr_ptr_eq?(symbol, "cuMemFree")
    if use_v2 then Ffi.ptr_add(cu_mem_free_v2, 0) else Ffi.ptr_add(cu_mem_free, 0) end
  elsif cstr_ptr_eq?(symbol, "cuMemAllocHost_v2")
    Ffi.ptr_add(cu_mem_alloc_host_v2, 0)
  elsif cstr_ptr_eq?(symbol, "cuMemAllocHost")
    if use_v2 then Ffi.ptr_add(cu_mem_alloc_host_v2, 0) else Ffi.ptr_add(cu_mem_alloc_host, 0) end
  elsif cstr_ptr_eq?(symbol, "cuMemHostAlloc")
    Ffi.ptr_add(cu_mem_host_alloc, 0)
  elsif cstr_ptr_eq?(symbol, "cuMemFreeHost")
    Ffi.ptr_add(cu_mem_free_host, 0)
  elsif cstr_ptr_eq?(symbol, "cuMemcpyHtoD_v2")
    Ffi.ptr_add(cu_memcpy_htod_v2, 0)
  elsif cstr_ptr_eq?(symbol, "cuMemcpyHtoD")
    if use_v2 then Ffi.ptr_add(cu_memcpy_htod_v2, 0) else Ffi.ptr_add(cu_memcpy_htod, 0) end
  elsif cstr_ptr_eq?(symbol, "cuMemcpyHtoDAsync_v2")
    Ffi.ptr_add(cu_memcpy_htod_async_v2, 0)
  elsif cstr_ptr_eq?(symbol, "cuMemcpyHtoDAsync")
    if use_v2 then Ffi.ptr_add(cu_memcpy_htod_async_v2, 0) else Ffi.ptr_add(cu_memcpy_htod_async, 0) end
  elsif cstr_ptr_eq?(symbol, "cuMemcpyDtoH_v2")
    Ffi.ptr_add(cu_memcpy_dtoh_v2, 0)
  elsif cstr_ptr_eq?(symbol, "cuMemcpyDtoH")
    if use_v2 then Ffi.ptr_add(cu_memcpy_dtoh_v2, 0) else Ffi.ptr_add(cu_memcpy_dtoh, 0) end
  elsif cstr_ptr_eq?(symbol, "cuMemcpyDtoHAsync_v2")
    Ffi.ptr_add(cu_memcpy_dtoh_async_v2, 0)
  elsif cstr_ptr_eq?(symbol, "cuMemcpyDtoHAsync")
    if use_v2 then Ffi.ptr_add(cu_memcpy_dtoh_async_v2, 0) else Ffi.ptr_add(cu_memcpy_dtoh_async, 0) end
  elsif cstr_ptr_eq?(symbol, "cuMemcpyDtoD_v2")
    Ffi.ptr_add(cu_memcpy_dtod_v2, 0)
  elsif cstr_ptr_eq?(symbol, "cuMemcpyDtoD")
    if use_v2 then Ffi.ptr_add(cu_memcpy_dtod_v2, 0) else Ffi.ptr_add(cu_memcpy_dtod, 0) end
  elsif cstr_ptr_eq?(symbol, "cuMemcpyDtoDAsync_v2")
    Ffi.ptr_add(cu_memcpy_dtod_async_v2, 0)
  elsif cstr_ptr_eq?(symbol, "cuMemcpyDtoDAsync")
    if use_v2 then Ffi.ptr_add(cu_memcpy_dtod_async_v2, 0) else Ffi.ptr_add(cu_memcpy_dtod_async, 0) end
  elsif cstr_ptr_eq?(symbol, "cuMemsetD8_v2")
    Ffi.ptr_add(cu_memset_d8_v2, 0)
  elsif cstr_ptr_eq?(symbol, "cuMemsetD8")
    if use_v2 then Ffi.ptr_add(cu_memset_d8_v2, 0) else Ffi.ptr_add(cu_memset_d8, 0) end
  elsif cstr_ptr_eq?(symbol, "cuMemsetD32_v2")
    Ffi.ptr_add(cu_memset_d32_v2, 0)
  elsif cstr_ptr_eq?(symbol, "cuMemsetD32")
    if use_v2 then Ffi.ptr_add(cu_memset_d32_v2, 0) else Ffi.ptr_add(cu_memset_d32, 0) end
  elsif cstr_ptr_eq?(symbol, "cuMemGetInfo_v2")
    Ffi.ptr_add(cu_mem_get_info_v2, 0)
  elsif cstr_ptr_eq?(symbol, "cuMemGetInfo")
    if use_v2 then Ffi.ptr_add(cu_mem_get_info_v2, 0) else Ffi.ptr_add(cu_mem_get_info, 0) end
  else
    Ffi.null
  end
end

def resolve_proc_exec(symbol: RawPtr, use_v2: Bool) -> RawPtr
  if cstr_ptr_eq?(symbol, "cuModuleLoadData")
    Ffi.ptr_add(cu_module_load_data, 0)
  elsif cstr_ptr_eq?(symbol, "cuModuleLoadDataEx")
    Ffi.ptr_add(cu_module_load_data_ex, 0)
  elsif cstr_ptr_eq?(symbol, "cuModuleLoadFatBinary")
    Ffi.ptr_add(cu_module_load_fat_binary, 0)
  elsif cstr_ptr_eq?(symbol, "cuModuleUnload")
    Ffi.ptr_add(cu_module_unload, 0)
  elsif cstr_ptr_eq?(symbol, "cuModuleGetFunction")
    Ffi.ptr_add(cu_module_get_function, 0)
  elsif cstr_ptr_eq?(symbol, "cuLaunchKernel")
    Ffi.ptr_add(cu_launch_kernel, 0)
  elsif cstr_ptr_eq?(symbol, "cuStreamCreate")
    Ffi.ptr_add(cu_stream_create, 0)
  elsif cstr_ptr_eq?(symbol, "cuStreamDestroy_v2")
    Ffi.ptr_add(cu_stream_destroy_v2, 0)
  elsif cstr_ptr_eq?(symbol, "cuStreamDestroy")
    if use_v2 then Ffi.ptr_add(cu_stream_destroy_v2, 0) else Ffi.ptr_add(cu_stream_destroy, 0) end
  elsif cstr_ptr_eq?(symbol, "cuStreamSynchronize")
    Ffi.ptr_add(cu_stream_synchronize, 0)
  elsif cstr_ptr_eq?(symbol, "cuStreamWaitEvent")
    Ffi.ptr_add(cu_stream_wait_event, 0)
  elsif cstr_ptr_eq?(symbol, "cuStreamQuery")
    Ffi.ptr_add(cu_stream_query, 0)
  elsif cstr_ptr_eq?(symbol, "cuEventCreate")
    Ffi.ptr_add(cu_event_create, 0)
  elsif cstr_ptr_eq?(symbol, "cuEventDestroy_v2")
    Ffi.ptr_add(cu_event_destroy_v2, 0)
  elsif cstr_ptr_eq?(symbol, "cuEventDestroy")
    if use_v2 then Ffi.ptr_add(cu_event_destroy_v2, 0) else Ffi.ptr_add(cu_event_destroy, 0) end
  elsif cstr_ptr_eq?(symbol, "cuEventRecord")
    Ffi.ptr_add(cu_event_record, 0)
  elsif cstr_ptr_eq?(symbol, "cuEventSynchronize")
    Ffi.ptr_add(cu_event_synchronize, 0)
  elsif cstr_ptr_eq?(symbol, "cuEventQuery")
    Ffi.ptr_add(cu_event_query, 0)
  elsif cstr_ptr_eq?(symbol, "cuEventElapsedTime")
    Ffi.ptr_add(cu_event_elapsed_time, 0)
  elsif cstr_ptr_eq?(symbol, "cuGetProcAddress")
    Ffi.ptr_add(cu_get_proc_address, 0)
  elsif cstr_ptr_eq?(symbol, "cuGetProcAddress_v2")
    Ffi.ptr_add(cu_get_proc_address_v2, 0)
  else
    Ffi.null
  end
end

# Resolves all 85 exported CUDA Driver API function pointers by C-string symbol name + version.
pub def resolve_cuda_proc_ptr(symbol: RawPtr, cuda_version: Int32) -> RawPtr
  return Ffi.null if Ffi.null?(symbol)
  use_v2 = cc.cuda_use_v2_symbol?(cuda_version)
  p1 = resolve_proc_core_dev_ctx(symbol, use_v2)
  return p1 if !Ffi.null?(p1)
  p2 = resolve_proc_mem(symbol, use_v2)
  return p2 if !Ffi.null?(p2)
  resolve_proc_exec(symbol, use_v2)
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
  write_ptr_out(pfn, ptr)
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
  write_ptr_out(pfn, ptr)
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
  elsif strview_eq?(name, "cuGetErrorName") || strview_eq?(name, "cuGetErrorString")
    13_u32
  elsif strview_eq?(name, "cuDevicePrimaryCtxRetain")
    14_u32
  elsif strview_eq?(name, "cuModuleLoadData")
    15_u32
  elsif strview_eq?(name, "cuMemcpyHtoD") || strview_eq?(name, "cuMemcpyHtoD_v2")
    16_u32
  elsif strview_eq?(name, "cuMemcpyDtoH") || strview_eq?(name, "cuMemcpyDtoH_v2")
    17_u32
  else
    0_u32
  end
end

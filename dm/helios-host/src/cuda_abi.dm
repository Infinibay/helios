# Helios Host — CUDA Driver ABI Constants, Verified Bounds Contracts, Canonical Encoders & `libcuda.so.1` Loader
# Owns:    CUDA_RESP_TAG_* (0..=8), named CU_* flags/limits, verified bounds/packing contracts, CudaDriverTable dlopen/dlsym
# Flow:    cuda_exec -> cuda_abi.{CudaDriverTable, encode_cuda_resp_*, verified contracts} -> libcuda.so.1 via Ffi.call
# Failure: missing libcuda.so.1 returns CudaDriverTable.empty (available? == false); zero -lcuda link dependency
# Debug:   HELIOS_DEBUG=gpu logs CUDA driver load / error diagnostics via helios_proto.debug_trace.cu_result_name

module HeliosHostCudaAbi

import std.core.endian as endian
import std.os.ffi as ffi
import helios_proto.opcodes as op

# ============================================================================
# 1. Constants, Flags & Canonical `CudaRpcResp` Tags (`0..=8`)
# ============================================================================

pub const CUDA_RESP_TAG_STATUS: UInt8 = 0_u8
pub const CUDA_RESP_TAG_I32: UInt8 = 1_u8
pub const CUDA_RESP_TAG_U64: UInt8 = 2_u8
pub const CUDA_RESP_TAG_MEM_INFO: UInt8 = 3_u8
pub const CUDA_RESP_TAG_NAME: UInt8 = 4_u8
pub const CUDA_RESP_TAG_DATA: UInt8 = 5_u8
pub const CUDA_RESP_TAG_F32: UInt8 = 6_u8
pub const CUDA_RESP_TAG_I32_PAIR: UInt8 = 7_u8
pub const CUDA_RESP_TAG_PARAM_INFO: UInt8 = 8_u8

pub const CUDA_MAX_ALLOC_BYTES: UInt64 = 1_099_511_627_776_u64   # 1 TiB cap
pub const CUDA_MAX_TRANSFER_BYTES: UInt64 = 67_108_864_u64       # 64 MiB per RPC
pub const CUDA_MAX_MODULE_BYTES: UInt64 = 67_108_864_u64         # 64 MiB cubin/fatbin/PTX
pub const CUDA_MAX_KERNEL_PARAMS: UInt64 = 256_u64
pub const CUDA_MAX_EXTRA_BYTES: UInt64 = 65_536_u64
pub const CUDA_MAX_MEMSET_D32_COUNT: UInt64 = 268_435_456_u64    # 1 GiB (256M u32s)

pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: Int32 = 75_i32
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: Int32 = 76_i32
pub const CU_MEMHOSTREGISTER_PORTABLE: UInt32 = 1_u32
pub const CU_MEMHOSTREGISTER_DEVICEMAP: UInt32 = 2_u32
pub const CU_EVENT_DISABLE_TIMING: UInt32 = 2_u32
pub const CUDA_PINNED_ASYNC_MAX_BYTES: UInt64 = 4_194_304_u64
pub const CU_LAUNCH_PARAM_BUFFER_POINTER_TAG: UInt64 = 1_u64
pub const CU_LAUNCH_PARAM_BUFFER_SIZE_TAG: UInt64 = 2_u64
pub const CU_LAUNCH_PARAM_END_TAG: UInt64 = 0_u64

const RTLD_LAZY: Int32 = 1_i32
const RTLD_LOCAL: Int32 = 0_i32

# ============================================================================
# 2. Formally Verified CUDA Bounds & Framing Contracts
# ============================================================================

pub verified total def cuda_launch_dims_valid?(
  gx: UInt32, gy: UInt32, gz: UInt32, bx: UInt32, by: UInt32, bz: UInt32
) -> res: Bool
  ensures (gx == 0_u32 || gy == 0_u32 || gz == 0_u32 ==> res == false)
  ensures (bx == 0_u32 || by == 0_u32 || bz == 0_u32 ==> res == false)
  ensures (bx > 1024_u32 || by > 1024_u32 || bz > 64_u32 ==> res == false)

  return false if gx == 0_u32 || gy == 0_u32 || gz == 0_u32
  return false if bx == 0_u32 || by == 0_u32 || bz == 0_u32
  return false if bx > 1024_u32 || by > 1024_u32 || bz > 64_u32
  bx.to_u64 * by.to_u64 * bz.to_u64 <= 1024_u64
end

pub verified total def cuda_alloc_bytes_valid?(bytes: UInt64, max_bytes: UInt64) -> res: Bool
  ensures (bytes == 0_u64 ==> res == false)
  ensures (bytes > max_bytes ==> res == false)
  ensures (bytes > 0_u64 && bytes <= max_bytes ==> res == true)

  bytes > 0_u64 && bytes <= max_bytes
end

pub verified total def cuda_copy_range_valid?(offset: UInt64, len: UInt64, total_size: UInt64) -> res: Bool
  ensures (offset > total_size ==> res == false)
  ensures (offset <= total_size && len <= total_size - offset ==> res == true)
  ensures (offset <= total_size && len > total_size - offset ==> res == false)

  offset <= total_size && len <= total_size - offset
end

pub verified total def cuda_memset_d32_bytes(count: UInt64) -> res: UInt64
  requires count <= 268435456_u64
  ensures  res == count * 4_u64
  ensures  res <= 1073741824_u64

  count * 4_u64
end

pub verified total def cuda_resp_tag_valid?(tag: UInt8) -> res: Bool
  ensures res == (tag <= 8_u8)

  tag <= 8_u8
end

pub verified total def cuda_param_count_valid?(count: UInt64) -> res: Bool
  ensures res == (count <= 256_u64)

  count <= CUDA_MAX_KERNEL_PARAMS
end

pub verified total def cuda_chunk_steps(total_bytes: UInt64) -> res: UInt64
  requires total_bytes <= 1073741824_u64
  ensures  (total_bytes == 0_u64 ==> res == 0_u64)
  ensures  (total_bytes > 0_u64 ==> res >= 1_u64)
  ensures  res <= 16_u64
  ensures  res * 67108864_u64 >= total_bytes

  mut rem = total_bytes
  mut steps: UInt64 = 0_u64
  while rem > 0_u64
    invariant rem <= total_bytes
    invariant (total_bytes == 0_u64 ==> steps == 0_u64)
    invariant (rem > 0_u64 ==> steps * 67108864_u64 + rem == total_bytes)
    invariant (rem == 0_u64 ==> steps <= 16_u64 && steps * 67108864_u64 >= total_bytes)
    invariant (rem < total_bytes ==> steps >= 1_u64)
    decreases rem

    step = if rem > CUDA_MAX_TRANSFER_BYTES then CUDA_MAX_TRANSFER_BYTES else rem end
    rem -= step
    steps += 1_u64
  end
  steps
end

pub verified total def cuda_packed_params_size(sizes: FixedArray[UInt64, 16], count: Size) -> res: UInt64
  requires count <= 16_u64
  requires forall k in 0_u64...count: sizes[k] <= 4096_u64
  ensures  (res % 8_u64) == 0_u64
  ensures  res <= count * 4104_u64

  mut total: UInt64 = 0_u64
  mut i: Size = 0_u64
  while i < count
    invariant i <= count
    invariant (total % 8_u64) == 0_u64
    invariant total <= i * 4104_u64
    decreases count - i

    raw_sz = if sizes[i] > 4096_u64 then 4096_u64 else sizes[i] end
    eff = if raw_sz == 0_u64 then 1_u64 else raw_sz end
    total += op.align_up_8(eff)
    i += 1_u64
  end
  total
end

# ============================================================================
# 3. Canonical `CudaRpcResp` Wire Encoders (`0..=8`)
# ============================================================================

def push_u32_le!(mut out: Array[UInt8], v: UInt32)
  b = endian.write_le_u32(v)
  out.push!(b[0]); out.push!(b[1]); out.push!(b[2]); out.push!(b[3])
end

def push_u64_le!(mut out: Array[UInt8], v: UInt64)
  b = endian.write_le_u64(v)
  out.push!(b[0]); out.push!(b[1]); out.push!(b[2]); out.push!(b[3])
  out.push!(b[4]); out.push!(b[5]); out.push!(b[6]); out.push!(b[7])
end

pub def encode_cuda_resp_status(cu_result: UInt32) -> Array[UInt8]
  mut p = Array[UInt8].with_capacity(5_u64)
  p.push!(CUDA_RESP_TAG_STATUS)
  push_u32_le!(mut p, cu_result)
  p
end

pub def encode_cuda_resp_i32(cu_result: UInt32, value: Int32) -> Array[UInt8]
  mut p = Array[UInt8].with_capacity(9_u64)
  p.push!(CUDA_RESP_TAG_I32)
  push_u32_le!(mut p, cu_result)
  push_u32_le!(mut p, value.to_u32)
  p
end

pub def encode_cuda_resp_u64(cu_result: UInt32, value: UInt64) -> Array[UInt8]
  mut p = Array[UInt8].with_capacity(13_u64)
  p.push!(CUDA_RESP_TAG_U64)
  push_u32_le!(mut p, cu_result)
  push_u64_le!(mut p, value)
  p
end

pub def encode_cuda_resp_mem_info(cu_result: UInt32, free_bytes: UInt64, total_bytes: UInt64) -> Array[UInt8]
  mut p = Array[UInt8].with_capacity(21_u64)
  p.push!(CUDA_RESP_TAG_MEM_INFO)
  push_u32_le!(mut p, cu_result)
  push_u64_le!(mut p, free_bytes)
  push_u64_le!(mut p, total_bytes)
  p
end

pub def encode_cuda_resp_name(cu_result: UInt32, name: StrView) -> Array[UInt8]
  mut p = Array[UInt8].with_capacity(9_u64 + name.size.to_u64)
  p.push!(CUDA_RESP_TAG_NAME)
  push_u32_le!(mut p, cu_result)
  push_u32_le!(mut p, name.size.to_u32)
  for i in 0...name.size
    p.push!(name.byte_at(i))
  end
  p
end

pub def encode_cuda_resp_data(cu_result: UInt32, data: Bytes) -> Array[UInt8]
  dlen = data.size
  mut p = Array[UInt8].filled(9_u64 + dlen, 0_u8)
  p[0] = CUDA_RESP_TAG_DATA
  r_le = endian.write_le_u32(cu_result)
  p[1] = r_le[0]; p[2] = r_le[1]; p[3] = r_le[2]; p[4] = r_le[3]
  l_le = endian.write_le_u32(dlen.to_u32)
  p[5] = l_le[0]; p[6] = l_le[1]; p[7] = l_le[2]; p[8] = l_le[3]
  if dlen > 0_u64
    trusted(reason: "bulk-copying CUDA response bytes into pre-sized reply buffer at offset 9") do
      dst_p = ffi.u64_to_ptr(ffi.ptr_to_u64(p.as_mut_ptr) + 9_u64)
      ffi.memmove!(dst_p, data.as_ptr, dlen)
    end
  end
  p
end

pub def encode_cuda_resp_f32_bits(cu_result: UInt32, f32_bits: UInt32) -> Array[UInt8]
  mut p = Array[UInt8].with_capacity(9_u64)
  p.push!(CUDA_RESP_TAG_F32)
  push_u32_le!(mut p, cu_result)
  push_u32_le!(mut p, f32_bits)
  p
end

pub def encode_cuda_resp_i32_pair(cu_result: UInt32, a: Int32, b: Int32) -> Array[UInt8]
  mut p = Array[UInt8].with_capacity(13_u64)
  p.push!(CUDA_RESP_TAG_I32_PAIR)
  push_u32_le!(mut p, cu_result)
  push_u32_le!(mut p, a.to_u32)
  push_u32_le!(mut p, b.to_u32)
  p
end

pub def encode_cuda_resp_param_info(cu_result: UInt32, offsets: Array[UInt32], sizes: Array[UInt32]) -> Array[UInt8]
  mut p = Array[UInt8].with_capacity(13_u64 + (offsets.size.to_u64 + sizes.size.to_u64) * 4_u64)
  p.push!(CUDA_RESP_TAG_PARAM_INFO)
  push_u32_le!(mut p, cu_result)
  push_u32_le!(mut p, offsets.size.to_u32)
  for i in 0_u64...offsets.size.to_u64
    push_u32_le!(mut p, offsets[i])
  end
  push_u32_le!(mut p, sizes.size.to_u32)
  for j in 0_u64...sizes.size.to_u64
    push_u32_le!(mut p, sizes[j])
  end
  p
end

# ============================================================================
# 4. Audited Dynamic `libcuda.so.1` Loader (`CudaDriverTable`)
# ============================================================================

extern_spec("libc")
  def cu_c_dlopen(filename: ffi.CStr, flags: Int32) -> RawPtr as "dlopen"
  def cu_c_dlsym(handle: RawPtr, symbol: ffi.CStr) -> RawPtr as "dlsym"
  def cu_c_dlclose(handle: RawPtr) -> Int32 as "dlclose"
end

def dlsym_opt(lib: RawPtr, sym: StrView) -> RawPtr
  s = sym.to_string
  trusted(reason: "dlsym lookup on valid dlopen handle with NUL-terminated symbol name") do
    libc.cu_c_dlsym(lib, s.as_cstr)
  end
end

pub struct CudaDriverTable
  lib_handle: RawPtr
  loaded: Bool
  fn_init: RawPtr
  fn_device_get_count: RawPtr
  fn_device_get: RawPtr
  fn_device_get_name: RawPtr
  fn_device_total_mem: RawPtr
  fn_device_get_attr: RawPtr
  fn_device_get_uuid: RawPtr
  fn_device_get_pci_bus_id: RawPtr
  fn_device_compute_capability: RawPtr
  fn_ctx_create: RawPtr
  fn_ctx_set_current: RawPtr
  fn_ctx_destroy: RawPtr
  fn_ctx_synchronize: RawPtr
  fn_ctx_get_limit: RawPtr
  fn_ctx_set_limit: RawPtr
  fn_ctx_get_stream_prio_range: RawPtr
  fn_mem_get_info: RawPtr
  fn_mem_alloc: RawPtr
  fn_mem_free: RawPtr
  fn_mem_host_register: RawPtr
  fn_mem_host_unregister: RawPtr
  fn_mem_alloc_host: RawPtr
  fn_mem_free_host: RawPtr
  fn_memcpy_htod: RawPtr
  fn_memcpy_dtoh: RawPtr
  fn_memcpy_dtod: RawPtr
  fn_memcpy_htod_async: RawPtr
  fn_memcpy_dtoh_async: RawPtr
  fn_memcpy_dtod_async: RawPtr
  fn_memset_d8: RawPtr
  fn_memset_d32: RawPtr
  fn_module_load_data: RawPtr
  fn_module_load_data_ex: RawPtr
  fn_module_unload: RawPtr
  fn_module_get_function: RawPtr
  fn_func_get_param_info: RawPtr
  fn_launch_kernel: RawPtr
  fn_stream_create: RawPtr
  fn_stream_destroy: RawPtr
  fn_stream_synchronize: RawPtr
  fn_stream_query: RawPtr
  fn_stream_wait_event: RawPtr
  fn_event_create: RawPtr
  fn_event_destroy: RawPtr
  fn_event_record: RawPtr
  fn_event_synchronize: RawPtr
  fn_event_query: RawPtr
  fn_event_elapsed_time: RawPtr
end

impl CudaDriverTable
  pub def empty -> CudaDriverTable
    CudaDriverTable.new(
      lib_handle: Ffi.null, loaded: false,
      fn_init: Ffi.null, fn_device_get_count: Ffi.null, fn_device_get: Ffi.null,
      fn_device_get_name: Ffi.null, fn_device_total_mem: Ffi.null, fn_device_get_attr: Ffi.null,
      fn_device_get_uuid: Ffi.null, fn_device_get_pci_bus_id: Ffi.null, fn_device_compute_capability: Ffi.null,
      fn_ctx_create: Ffi.null, fn_ctx_set_current: Ffi.null, fn_ctx_destroy: Ffi.null,
      fn_ctx_synchronize: Ffi.null, fn_ctx_get_limit: Ffi.null, fn_ctx_set_limit: Ffi.null,
      fn_ctx_get_stream_prio_range: Ffi.null, fn_mem_get_info: Ffi.null, fn_mem_alloc: Ffi.null,
      fn_mem_free: Ffi.null, fn_mem_host_register: Ffi.null, fn_mem_host_unregister: Ffi.null,
      fn_mem_alloc_host: Ffi.null, fn_mem_free_host: Ffi.null, fn_memcpy_htod: Ffi.null,
      fn_memcpy_dtoh: Ffi.null, fn_memcpy_dtod: Ffi.null, fn_memcpy_htod_async: Ffi.null,
      fn_memcpy_dtoh_async: Ffi.null, fn_memcpy_dtod_async: Ffi.null, fn_memset_d8: Ffi.null,
      fn_memset_d32: Ffi.null, fn_module_load_data: Ffi.null, fn_module_load_data_ex: Ffi.null,
      fn_module_unload: Ffi.null, fn_module_get_function: Ffi.null, fn_func_get_param_info: Ffi.null,
      fn_launch_kernel: Ffi.null, fn_stream_create: Ffi.null, fn_stream_destroy: Ffi.null,
      fn_stream_synchronize: Ffi.null, fn_stream_query: Ffi.null, fn_stream_wait_event: Ffi.null,
      fn_event_create: Ffi.null, fn_event_destroy: Ffi.null, fn_event_record: Ffi.null,
      fn_event_synchronize: Ffi.null, fn_event_query: Ffi.null, fn_event_elapsed_time: Ffi.null
    )
  end

  pub def load -> CudaDriverTable
    lib_name = "libcuda.so.1"
    h = trusted(reason: "dynamic dlopen of optional libcuda.so.1") do
      libc.cu_c_dlopen(lib_name.as_cstr, RTLD_LAZY | RTLD_LOCAL)
    end
    return CudaDriverTable.empty if Ffi.null?(h)
    p_init = dlsym_opt(h, "cuInit")
    p_cnt = dlsym_opt(h, "cuDeviceGetCount")
    p_ctx = dlsym_opt(h, "cuCtxCreate_v2")
    p_alc = dlsym_opt(h, "cuMemAlloc_v2")
    p_fre = dlsym_opt(h, "cuMemFree_v2")
    if Ffi.null?(p_init) || Ffi.null?(p_cnt) || Ffi.null?(p_ctx) || Ffi.null?(p_alc) || Ffi.null?(p_fre)
      trusted(reason: "closing incomplete libcuda.so.1 handle") do
        _ = libc.cu_c_dlclose(h)
      end
      return CudaDriverTable.empty
    end
    CudaDriverTable.new(
      lib_handle: h, loaded: true,
      fn_init: p_init, fn_device_get_count: p_cnt,
      fn_device_get: dlsym_opt(h, "cuDeviceGet"),
      fn_device_get_name: dlsym_opt(h, "cuDeviceGetName"),
      fn_device_total_mem: dlsym_opt(h, "cuDeviceTotalMem_v2"),
      fn_device_get_attr: dlsym_opt(h, "cuDeviceGetAttribute"),
      fn_device_get_uuid: dlsym_opt(h, "cuDeviceGetUuid"),
      fn_device_get_pci_bus_id: dlsym_opt(h, "cuDeviceGetPCIBusId"),
      fn_device_compute_capability: dlsym_opt(h, "cuDeviceComputeCapability"),
      fn_ctx_create: p_ctx,
      fn_ctx_set_current: dlsym_opt(h, "cuCtxSetCurrent"),
      fn_ctx_destroy: dlsym_opt(h, "cuCtxDestroy_v2"),
      fn_ctx_synchronize: dlsym_opt(h, "cuCtxSynchronize"),
      fn_ctx_get_limit: dlsym_opt(h, "cuCtxGetLimit"),
      fn_ctx_set_limit: dlsym_opt(h, "cuCtxSetLimit"),
      fn_ctx_get_stream_prio_range: dlsym_opt(h, "cuCtxGetStreamPriorityRange"),
      fn_mem_get_info: dlsym_opt(h, "cuMemGetInfo_v2"),
      fn_mem_alloc: p_alc, fn_mem_free: p_fre,
      fn_mem_host_register: dlsym_opt(h, "cuMemHostRegister_v2"),
      fn_mem_host_unregister: dlsym_opt(h, "cuMemHostUnregister"),
      fn_mem_alloc_host: dlsym_opt(h, "cuMemAllocHost_v2"),
      fn_mem_free_host: dlsym_opt(h, "cuMemFreeHost"),
      fn_memcpy_htod: dlsym_opt(h, "cuMemcpyHtoD_v2"),
      fn_memcpy_dtoh: dlsym_opt(h, "cuMemcpyDtoH_v2"),
      fn_memcpy_dtod: dlsym_opt(h, "cuMemcpyDtoD_v2"),
      fn_memcpy_htod_async: dlsym_opt(h, "cuMemcpyHtoDAsync_v2"),
      fn_memcpy_dtoh_async: dlsym_opt(h, "cuMemcpyDtoHAsync_v2"),
      fn_memcpy_dtod_async: dlsym_opt(h, "cuMemcpyDtoDAsync_v2"),
      fn_memset_d8: dlsym_opt(h, "cuMemsetD8_v2"),
      fn_memset_d32: dlsym_opt(h, "cuMemsetD32_v2"),
      fn_module_load_data: dlsym_opt(h, "cuModuleLoadData"),
      fn_module_load_data_ex: dlsym_opt(h, "cuModuleLoadDataEx"),
      fn_module_unload: dlsym_opt(h, "cuModuleUnload"),
      fn_module_get_function: dlsym_opt(h, "cuModuleGetFunction"),
      fn_func_get_param_info: dlsym_opt(h, "cuFuncGetParamInfo"),
      fn_launch_kernel: dlsym_opt(h, "cuLaunchKernel"),
      fn_stream_create: dlsym_opt(h, "cuStreamCreate"),
      fn_stream_destroy: dlsym_opt(h, "cuStreamDestroy_v2"),
      fn_stream_synchronize: dlsym_opt(h, "cuStreamSynchronize"),
      fn_stream_query: dlsym_opt(h, "cuStreamQuery"),
      fn_stream_wait_event: dlsym_opt(h, "cuStreamWaitEvent"),
      fn_event_create: dlsym_opt(h, "cuEventCreate"),
      fn_event_destroy: dlsym_opt(h, "cuEventDestroy_v2"),
      fn_event_record: dlsym_opt(h, "cuEventRecord"),
      fn_event_synchronize: dlsym_opt(h, "cuEventSynchronize"),
      fn_event_query: dlsym_opt(h, "cuEventQuery"),
      fn_event_elapsed_time: dlsym_opt(h, "cuEventElapsedTime")
    )
  end

  pub def available? -> Bool = @loaded

  pub def close!
    if @loaded && !Ffi.null?(@lib_handle)
      h = @lib_handle
      @lib_handle = Ffi.null
      @loaded = false
      trusted(reason: "closing owned libcuda.so.1 dlopen handle once") do
        _ = libc.cu_c_dlclose(h)
      end
    end
  end
end

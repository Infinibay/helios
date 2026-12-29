# Helios Host — Real Dynamic CUDA Driver API Execution Engine (`libcuda.so.1`)
#
# Multi-vendor & 100% Pure Demantoid production parity guarantees:
# - ZERO `-lcuda` link dependency and ZERO custom C files: loads `libcuda.so.1` strictly
#   at runtime via `dlopen`/`dlsym` and invokes symbols via native `Ffi.call[UInt32](...)`.
#   Degrades cleanly (`available? == false`) on AMD/Intel/CPU hosts.
# - 100% wire-exact `OP_CUDA_*` (`0x0A01..=0x0A28`) request decoding & canonical
#   1-byte tagged `CudaRpcResp` (`0..=8`) encoding matching `helios/crates/helios-proto/src/cuda.rs`
#   and `helios/dm/helios-cuda-icd/src/rpc_codec.dm`.
# - Shared `HeliosVramLedger` quota enforcement + per-owner-group deterministic VRAM
#   reclamation on guest process disconnect (`reclaim_owner_group!` / `teardown!`).

module HeliosHostCudaExec

import std.core.endian as endian
import std.os.ffi as ffi
import gpu_backend as gpu
import vram_ledger as ledger
import helios_proto.opcodes as op
import helios_proto.codec as codec
import helios_proto.events as events
import helios_shm.layout as shm_layout

# ============================================================================
# 1. Constants & Canonical `CudaRpcResp` Tags (`0..=8`, `helios-proto/src/cuda.rs`)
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

const RTLD_LAZY: Int32 = 1_i32
const RTLD_LOCAL: Int32 = 0_i32

# ============================================================================
# 2. Formally Verified CUDA Bounds & Framing Contracts
# ============================================================================

pub verified total def cuda_launch_dims_valid?(
  gx: UInt32,
  gy: UInt32,
  gz: UInt32,
  bx: UInt32,
  by: UInt32,
  bz: UInt32
) -> res: Bool
  ensures (gx == 0_u32 || gy == 0_u32 || gz == 0_u32 ==> res == false)
  ensures (bx == 0_u32 || by == 0_u32 || bz == 0_u32 ==> res == false)
  ensures (bx > 1024_u32 || by > 1024_u32 || bz > 64_u32 ==> res == false)

  if gx == 0_u32 || gy == 0_u32 || gz == 0_u32
    return false
  end
  if bx == 0_u32 || by == 0_u32 || bz == 0_u32
    return false
  end
  if bx > 1024_u32 || by > 1024_u32 || bz > 64_u32
    return false
  end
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

# Formally verified CUDA 64 MiB chunked transfer step counter proving exact bounded coverage.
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

# Formally verified 8-byte aligned kernel-parameter packing loop proving alignment & overflow safety.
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
    aligned = op.align_up_8(eff)
    total += aligned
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

pub def encode_cuda_resp_param_info(
  cu_result: UInt32,
  offsets: Array[UInt32],
  sizes: Array[UInt32]
) -> Array[UInt8]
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
# 4. Audited FFI Boundary: Dynamic `dlopen`/`dlsym` + Native `Ffi.call[UInt32]`
# ============================================================================

extern_spec("libc")
  def cu_c_dlopen(filename: ffi.CStr, flags: Int32) -> RawPtr as "dlopen"
  def cu_c_dlsym(handle: RawPtr, symbol: ffi.CStr) -> RawPtr as "dlsym"
  def cu_c_dlclose(handle: RawPtr) -> Int32 as "dlclose"
end

def cu_ptr_from_u64(addr: UInt64) -> RawPtr
  trusted(reason: "reconstructing opaque CUDA handle pointer from u64") do
    ffi.u64_to_ptr(addr)
  end
end

def dlsym_opt(lib: RawPtr, sym: StrView) -> RawPtr
  s = sym.to_string
  trusted(reason: "dlsym lookup on valid dlopen handle with NUL-terminated symbol name") do
    libc.cu_c_dlsym(lib, s.as_cstr)
  end
end

def read_cstr_bytes(buf: Bytes, max_len: UInt64) -> String
  mut out = String.with_capacity(64)
  mut i: UInt64 = 0_u64
  while i < max_len && i < buf.size
    b = buf[i]
    break if b == 0_u8
    out.push_byte!(b)
    i += 1_u64
  end
  out
end

def write_u64_at!(mut buf: Array[UInt8], off: UInt64, v: UInt64)
  le = endian.write_le_u64(v)
  for i in 0_u64...8_u64
    buf[off + i] = le[i.to_i64]
  end
end

# ============================================================================
# 5. Dynamic `libcuda.so.1` Function Table
# ============================================================================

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
      lib_handle: Ffi.null,
      loaded: false,
      fn_init: Ffi.null,
      fn_device_get_count: Ffi.null,
      fn_device_get: Ffi.null,
      fn_device_get_name: Ffi.null,
      fn_device_total_mem: Ffi.null,
      fn_device_get_attr: Ffi.null,
      fn_device_get_uuid: Ffi.null,
      fn_device_get_pci_bus_id: Ffi.null,
      fn_device_compute_capability: Ffi.null,
      fn_ctx_create: Ffi.null,
      fn_ctx_set_current: Ffi.null,
      fn_ctx_destroy: Ffi.null,
      fn_ctx_synchronize: Ffi.null,
      fn_ctx_get_limit: Ffi.null,
      fn_ctx_set_limit: Ffi.null,
      fn_ctx_get_stream_prio_range: Ffi.null,
      fn_mem_get_info: Ffi.null,
      fn_mem_alloc: Ffi.null,
      fn_mem_free: Ffi.null,
      fn_mem_host_register: Ffi.null,
      fn_mem_host_unregister: Ffi.null,
      fn_mem_alloc_host: Ffi.null,
      fn_mem_free_host: Ffi.null,
      fn_memcpy_htod: Ffi.null,
      fn_memcpy_dtoh: Ffi.null,
      fn_memcpy_dtod: Ffi.null,
      fn_memcpy_htod_async: Ffi.null,
      fn_memcpy_dtoh_async: Ffi.null,
      fn_memcpy_dtod_async: Ffi.null,
      fn_memset_d8: Ffi.null,
      fn_memset_d32: Ffi.null,
      fn_module_load_data: Ffi.null,
      fn_module_load_data_ex: Ffi.null,
      fn_module_unload: Ffi.null,
      fn_module_get_function: Ffi.null,
      fn_func_get_param_info: Ffi.null,
      fn_launch_kernel: Ffi.null,
      fn_stream_create: Ffi.null,
      fn_stream_destroy: Ffi.null,
      fn_stream_synchronize: Ffi.null,
      fn_stream_query: Ffi.null,
      fn_stream_wait_event: Ffi.null,
      fn_event_create: Ffi.null,
      fn_event_destroy: Ffi.null,
      fn_event_record: Ffi.null,
      fn_event_synchronize: Ffi.null,
      fn_event_query: Ffi.null,
      fn_event_elapsed_time: Ffi.null
    )
  end

  pub def load -> CudaDriverTable
    lib_name = "libcuda.so.1"
    h = trusted(reason: "dynamic dlopen of optional libcuda.so.1") do
      libc.cu_c_dlopen(lib_name.as_cstr, RTLD_LAZY | RTLD_LOCAL)
    end
    if Ffi.null?(h)
      return CudaDriverTable.empty
    end
    p_init = dlsym_opt(h, "cuInit")
    p_cnt = dlsym_opt(h, "cuDeviceGetCount")
    p_ctx = dlsym_opt(h, "cuCtxCreate_v2")
    p_alc = dlsym_opt(h, "cuMemAlloc_v2")
    p_fre = dlsym_opt(h, "cuMemFree_v2")
    ready = !Ffi.null?(p_init) && !Ffi.null?(p_cnt) && !Ffi.null?(p_ctx) && !Ffi.null?(p_alc) && !Ffi.null?(p_fre)
    if !ready
      trusted(reason: "closing incomplete libcuda.so.1 handle") do
        _ = libc.cu_c_dlclose(h)
      end
      return CudaDriverTable.empty
    end
    CudaDriverTable.new(
      lib_handle: h,
      loaded: true,
      fn_init: p_init,
      fn_device_get_count: p_cnt,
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
      fn_mem_alloc: p_alc,
      fn_mem_free: p_fre,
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

# ============================================================================
# 6. Per-Session Real CUDA Execution Engine (`CudaSessionEngine`)
# ============================================================================

struct CudaCtxEntry
  ctx_id: UInt64
  raw_ctx: UInt64
  ordinal: Int32
  owner_group_id: UInt64
  alive: Bool
end

struct CudaAllocEntry
  ctx_id: UInt64
  device_ptr: UInt64
  size: UInt64
  owner_group_id: UInt64
  alive: Bool
end

struct CudaModuleEntry
  module_id: UInt64
  ctx_id: UInt64
  raw_module: UInt64
  owner_group_id: UInt64
  alive: Bool
end

struct CudaFuncEntry
  func_id: UInt64
  ctx_id: UInt64
  module_id: UInt64
  raw_func: UInt64
  alive: Bool
end

struct CudaStreamEntry
  stream_id: UInt64
  ctx_id: UInt64
  raw_stream: UInt64
  owner_group_id: UInt64
  alive: Bool
end

struct CudaEventEntry
  event_id: UInt64
  ctx_id: UInt64
  raw_event: UInt64
  owner_group_id: UInt64
  alive: Bool
end

pub struct CudaDispatchReply
  payload: Array[UInt8]
  pressure_event: Option[events.VramPressureEvent]
end

pub struct CudaSessionEngine
  driver: CudaDriverTable
  initialized: Bool
  active_ctx_id: UInt64
  pinned_shm_addr: UInt64
  pinned_shm_len: UInt64
  pending_shm_addr: UInt64
  pending_shm_len: UInt64
  pinned_ring_ptrs: FixedArray[UInt64, 8]
  pinned_ring_caps: FixedArray[UInt64, 8]
  pinned_ring_events: FixedArray[UInt64, 8]
  pinned_ring_busy: FixedArray[Bool, 8]
  pinned_ring_cursor: UInt64
  pinned_ring_ctx_id: UInt64
  launch_flat_params: Array[UInt8]
  launch_offsets: Array[UInt64]
  launch_ptr_table: Array[UInt8]
  contexts: Array[CudaCtxEntry]
  allocs: Array[CudaAllocEntry]
  modules: Array[CudaModuleEntry]
  funcs: Array[CudaFuncEntry]
  streams: Array[CudaStreamEntry]
  events_tbl: Array[CudaEventEntry]
  next_ctx_id: UInt64
  next_mod_id: UInt64
  next_func_id: UInt64
  next_stream_id: UInt64
  next_event_id: UInt64
end

const CU_MEMHOSTREGISTER_PORTABLE: UInt32 = 1_u32
const CU_MEMHOSTREGISTER_DEVICEMAP: UInt32 = 2_u32
const CU_EVENT_DISABLE_TIMING: UInt32 = 2_u32
const CUDA_PINNED_ASYNC_MAX_BYTES: UInt64 = 4194304_u64

impl CudaSessionEngine
  pub def create(enable_driver: Bool) -> CudaSessionEngine
    drv = if enable_driver then CudaDriverTable.load else CudaDriverTable.empty end
    CudaSessionEngine.new(
      driver: take drv,
      initialized: false,
      active_ctx_id: 0_u64,
      pinned_shm_addr: 0_u64,
      pinned_shm_len: 0_u64,
      pending_shm_addr: 0_u64,
      pending_shm_len: 0_u64,
      pinned_ring_ptrs: FixedArray.filled(0_u64),
      pinned_ring_caps: FixedArray.filled(0_u64),
      pinned_ring_events: FixedArray.filled(0_u64),
      pinned_ring_busy: FixedArray.filled(false),
      pinned_ring_cursor: 0_u64,
      pinned_ring_ctx_id: 0_u64,
      launch_flat_params: Array[UInt8].with_capacity(512_u64),
      launch_offsets: Array[UInt64].with_capacity(32_u64),
      launch_ptr_table: Array[UInt8].filled(256_u64, 0_u8),
      contexts: Array[CudaCtxEntry].new,
      allocs: Array[CudaAllocEntry].new,
      modules: Array[CudaModuleEntry].new,
      funcs: Array[CudaFuncEntry].new,
      streams: Array[CudaStreamEntry].new,
      events_tbl: Array[CudaEventEntry].new,
      next_ctx_id: 1_u64,
      next_mod_id: 1_u64,
      next_func_id: 1_u64,
      next_stream_id: 1_u64,
      next_event_id: 1_u64
    )
  end

  pub def available? -> Bool = @driver.available?
  pub def pinned_shm_registered? -> Bool = @pinned_shm_len > 0_u64

  def try_pin_shm_range!(base_addr: UInt64, byte_len: UInt64) -> Bool
    return false if !@driver.available? || Ffi.null?(@driver.fn_mem_host_register)
    return false if base_addr == 0_u64 || byte_len == 0_u64
    return true if @pinned_shm_addr == base_addr && @pinned_shm_len == byte_len
    return false if ensure_init! != gpu.CUDA_SUCCESS
    base_ptr = cu_ptr_from_u64(base_addr)
    rc = trusted(reason: "pinning contiguous VM ShmRegion via cuMemHostRegister_v2 for zero-copy PCIe DMA") do
      Ffi.call[UInt32](@driver.fn_mem_host_register, base_ptr, byte_len, CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP)
    end
    if rc == gpu.CUDA_SUCCESS
      @pinned_shm_addr = base_addr
      @pinned_shm_len = byte_len
      @pending_shm_addr = 0_u64
      @pending_shm_len = 0_u64
      true
    else
      rc2 = trusted(reason: "pinning contiguous VM ShmRegion via cuMemHostRegister_v2(PORTABLE)") do
        Ffi.call[UInt32](@driver.fn_mem_host_register, base_ptr, byte_len, CU_MEMHOSTREGISTER_PORTABLE)
      end
      if rc2 == gpu.CUDA_SUCCESS
        @pinned_shm_addr = base_addr
        @pinned_shm_len = byte_len
        @pending_shm_addr = 0_u64
        @pending_shm_len = 0_u64
        true
      else
        false
      end
    end
  end

  # Registers a VM's contiguous `ShmRegion` (`BulkArena` + `COHERENT_SHM`) once with CUDA
  # via `cuMemHostRegister_v2` for ~22+ GB/s PCIe Gen4 pinned DMA. If no CUcontext exists yet
  # at worker startup, caches `(base_addr, byte_len)` and pins automatically on first `OP_CUDA_CTX_CREATE`.
  pub def register_pinned_shm!(base_ptr: RawPtr, byte_len: UInt64) -> Bool
    return false if !@driver.available? || Ffi.null?(@driver.fn_mem_host_register)
    return false if Ffi.null?(base_ptr) || byte_len == 0_u64
    base_addr = ffi.ptr_to_u64(base_ptr)
    return true if @pinned_shm_addr == base_addr && @pinned_shm_len == byte_len
    unregister_pinned_shm!
    if try_pin_shm_range!(base_addr, byte_len)
      return true
    end
    # Defer pinning until first CUcontext is bound (cuMemHostRegister requires an active CUcontext)
    @pending_shm_addr = base_addr
    @pending_shm_len = byte_len
    false
  end

  pub def unregister_pinned_shm!
    @pending_shm_addr = 0_u64
    @pending_shm_len = 0_u64
    return if @pinned_shm_len == 0_u64 || @pinned_shm_addr == 0_u64
    addr = @pinned_shm_addr
    @pinned_shm_addr = 0_u64
    @pinned_shm_len = 0_u64
    if @driver.available? && !Ffi.null?(@driver.fn_mem_host_unregister)
      trusted(reason: "unregistering pinned VM ShmRegion via cuMemHostUnregister") do
        _ = Ffi.call[UInt32](@driver.fn_mem_host_unregister, cu_ptr_from_u64(addr))
      end
    end
  end

  def destroy_pinned_ring!
    if @driver.available? && @pinned_ring_ctx_id != 0_u64 && bind_ctx!(@pinned_ring_ctx_id) == gpu.CUDA_SUCCESS
      for i in 0...8
        if @pinned_ring_events[i] != 0_u64 && !Ffi.null?(@driver.fn_event_destroy)
          trusted(reason: "destroying pinned async ring CUevent while owning CUcontext is alive") do
            _ = Ffi.call[UInt32](@driver.fn_event_destroy, cu_ptr_from_u64(@pinned_ring_events[i]))
          end
        end
        if @pinned_ring_ptrs[i] != 0_u64 && !Ffi.null?(@driver.fn_mem_free_host)
          trusted(reason: "freeing pinned async staging host buffer via cuMemFreeHost while owning CUcontext is alive") do
            _ = Ffi.call[UInt32](@driver.fn_mem_free_host, cu_ptr_from_u64(@pinned_ring_ptrs[i]))
          end
        end
      end
    end
    @pinned_ring_ptrs = FixedArray.filled(0_u64)
    @pinned_ring_caps = FixedArray.filled(0_u64)
    @pinned_ring_events = FixedArray.filled(0_u64)
    @pinned_ring_busy = FixedArray.filled(false)
    @pinned_ring_cursor = 0_u64
    @pinned_ring_ctx_id = 0_u64
  end

  def retire_pinned_ring!
    return if !@driver.available? || Ffi.null?(@driver.fn_event_query)
    for i in 0...8
      if @pinned_ring_busy[i] && @pinned_ring_events[i] != 0_u64
        rc = trusted(reason: "non-blocking cuEventQuery on async pinned HtoD staging slot") do
          Ffi.call[UInt32](@driver.fn_event_query, cu_ptr_from_u64(@pinned_ring_events[i]))
        end
        if rc == gpu.CUDA_SUCCESS
          @pinned_ring_busy[i] = false
        end
      end
    end
  end

  def acquire_pinned_ring_slot!(cid: UInt64, needed_bytes: UInt64) -> Option[Int64]
    return None if !@driver.available? || Ffi.null?(@driver.fn_mem_alloc_host) || Ffi.null?(@driver.fn_event_create)
    if @pinned_ring_ctx_id != 0_u64 && @pinned_ring_ctx_id != cid
      destroy_pinned_ring!
      return None if bind_ctx!(cid) != gpu.CUDA_SUCCESS
    end
    if @pinned_ring_ctx_id == 0_u64
      @pinned_ring_ctx_id = cid
    end
    retire_pinned_ring!
    s = (@pinned_ring_cursor & 7_u64).to_int
    @pinned_ring_cursor = (@pinned_ring_cursor + 1_u64) & 7_u64
    if @pinned_ring_busy[s] && @pinned_ring_events[s] != 0_u64
      _ = trusted(reason: "waiting on recycled pinned async staging slot event") do
        Ffi.call[UInt32](@driver.fn_event_synchronize, cu_ptr_from_u64(@pinned_ring_events[s]))
      end
      @pinned_ring_busy[s] = false
    end
    if @pinned_ring_caps[s] < needed_bytes
      if @pinned_ring_ptrs[s] != 0_u64 && !Ffi.null?(@driver.fn_mem_free_host)
        trusted(reason: "freeing undersized pinned staging slot before grow") do
          _ = Ffi.call[UInt32](@driver.fn_mem_free_host, cu_ptr_from_u64(@pinned_ring_ptrs[s]))
        end
        @pinned_ring_ptrs[s] = 0_u64
        @pinned_ring_caps[s] = 0_u64
      end
      alloc_sz = if needed_bytes < 65536_u64 then 65536_u64 else needed_bytes end
      mut p_out = Array[UInt8].filled(8_u64, 0_u8)
      rc_a = trusted(reason: "allocating pinned host staging buffer via cuMemAllocHost_v2") do
        Ffi.call[UInt32](@driver.fn_mem_alloc_host, p_out.as_mut_ptr, alloc_sz)
      end
      return None if rc_a != gpu.CUDA_SUCCESS
      @pinned_ring_ptrs[s] = endian.read_le_u64(p_out.as_bytes, 0_u64)
      @pinned_ring_caps[s] = alloc_sz
    end
    if @pinned_ring_events[s] == 0_u64
      mut ev_out = Array[UInt8].filled(8_u64, 0_u8)
      rc_e = trusted(reason: "creating pinned async ring CUevent(DISABLE_TIMING)") do
        Ffi.call[UInt32](@driver.fn_event_create, ev_out.as_mut_ptr, CU_EVENT_DISABLE_TIMING)
      end
      return None if rc_e != gpu.CUDA_SUCCESS
      @pinned_ring_events[s] = endian.read_le_u64(ev_out.as_bytes, 0_u64)
    end
    Some(s)
  end

  pub def live_alloc_count -> UInt64
    mut c: UInt64 = 0_u64
    for i in 0_u64...@allocs.size.to_u64
      if @allocs[i].alive then c += 1_u64 end
    end
    c
  end

  pub def live_context_count -> UInt64
    mut c: UInt64 = 0_u64
    for i in 0_u64...@contexts.size.to_u64
      if @contexts[i].alive then c += 1_u64 end
    end
    c
  end

  def ensure_init! -> UInt32
    return gpu.CUDA_ERROR_NO_DEVICE if !@driver.available?
    return gpu.CUDA_SUCCESS if @initialized
    rc = trusted(reason: "invoking cuInit(0) on loaded libcuda.so.1") do
      Ffi.call[UInt32](@driver.fn_init, 0_u32)
    end
    if rc == gpu.CUDA_SUCCESS
      @initialized = true
    end
    rc
  end

  def find_ctx_raw(ctx_id: UInt64) -> Option[UInt64]
    if ctx_id > 0_u64
      idx = ctx_id - 1_u64
      if idx < @contexts.size.to_u64 && @contexts[idx].ctx_id == ctx_id
        if @contexts[idx].alive
          return Some(@contexts[idx].raw_ctx)
        end
        return None
      end
    end
    for i in 0_u64...@contexts.size.to_u64
      if @contexts[i].alive && @contexts[i].ctx_id == ctx_id
        return Some(@contexts[i].raw_ctx)
      end
    end
    None
  end

  def bind_ctx!(ctx_id: UInt64) -> UInt32
    if @active_ctx_id == ctx_id && ctx_id != 0_u64
      if find_ctx_raw(ctx_id).some?
        return gpu.CUDA_SUCCESS
      end
      @active_ctx_id = 0_u64
    end
    raw = match find_ctx_raw(ctx_id)
      when Some(p) then p
      when None    then return gpu.CUDA_ERROR_INVALID_HANDLE
    end
    rc = trusted(reason: "binding valid CUcontext via cuCtxSetCurrent") do
      Ffi.call[UInt32](@driver.fn_ctx_set_current, cu_ptr_from_u64(raw))
    end
    if rc == gpu.CUDA_SUCCESS
      @active_ctx_id = ctx_id
    end
    rc
  end

  def resolve_stream_ptr(ctx_id: UInt64, stream_id: UInt64) -> Option[RawPtr]
    return Some(Ffi.null) if stream_id == 0_u64
    idx = stream_id - 1_u64
    if idx < @streams.size.to_u64 && @streams[idx].stream_id == stream_id
      if @streams[idx].alive && @streams[idx].ctx_id == ctx_id
        return Some(cu_ptr_from_u64(@streams[idx].raw_stream))
      end
      return None
    end
    for i in 0_u64...@streams.size.to_u64
      if @streams[i].alive && @streams[i].ctx_id == ctx_id && @streams[i].stream_id == stream_id
        return Some(cu_ptr_from_u64(@streams[i].raw_stream))
      end
    end
    None
  end

  def resolve_event_ptr(ctx_id: UInt64, event_id: UInt64) -> Option[RawPtr]
    if event_id > 0_u64
      idx = event_id - 1_u64
      if idx < @events_tbl.size.to_u64 && @events_tbl[idx].event_id == event_id
        if @events_tbl[idx].alive && @events_tbl[idx].ctx_id == ctx_id
          return Some(cu_ptr_from_u64(@events_tbl[idx].raw_event))
        end
        return None
      end
    end
    for i in 0_u64...@events_tbl.size.to_u64
      if @events_tbl[i].alive && @events_tbl[i].ctx_id == ctx_id && @events_tbl[i].event_id == event_id
        return Some(cu_ptr_from_u64(@events_tbl[i].raw_event))
      end
    end
    None
  end

  def resolve_func_ptr(ctx_id: UInt64, func_id: UInt64) -> Option[RawPtr]
    if func_id > 0_u64
      idx = func_id - 1_u64
      if idx < @funcs.size.to_u64 && @funcs[idx].func_id == func_id
        if @funcs[idx].alive && @funcs[idx].ctx_id == ctx_id
          return Some(cu_ptr_from_u64(@funcs[idx].raw_func))
        end
        return None
      end
    end
    for i in 0_u64...@funcs.size.to_u64
      if @funcs[i].alive && @funcs[i].ctx_id == ctx_id && @funcs[i].func_id == func_id
        return Some(cu_ptr_from_u64(@funcs[i].raw_func))
      end
    end
    None
  end

  def resolve_device_handle(ordinal: Int32) -> Result[Int32, UInt32]
    rc_init = ensure_init!
    return Err(rc_init) if rc_init != gpu.CUDA_SUCCESS
    return Err(gpu.CUDA_ERROR_INVALID_DEVICE) if ordinal < 0_i32
    mut dev_buf = Array[UInt8].filled(4_u64, 0_u8)
    rc = trusted(reason: "cuDeviceGet(&dev, ordinal) on loaded libcuda.so.1") do
      Ffi.call[UInt32](@driver.fn_device_get, dev_buf.as_mut_ptr, ordinal)
    end
    if rc != gpu.CUDA_SUCCESS
      return Err(rc)
    end
    Ok(endian.read_le_u32(dev_buf.as_bytes, 0_u64).to_i32)
  end

  pub def device_compute_capability!(ordinal: Int32) -> Result[(Int32, Int32), UInt32]
    dev = try resolve_device_handle(ordinal)
    if !Ffi.null?(@driver.fn_device_compute_capability)
      mut maj_buf = Array[UInt8].filled(4_u64, 0_u8)
      mut min_buf = Array[UInt8].filled(4_u64, 0_u8)
      rc = trusted(reason: "invoking cuDeviceComputeCapability(&major, &minor, dev) via Ffi.call") do
        Ffi.call[UInt32](@driver.fn_device_compute_capability, maj_buf.as_mut_ptr, min_buf.as_mut_ptr, dev)
      end
      return Err(rc) if rc != gpu.CUDA_SUCCESS
      maj = endian.read_le_u32(maj_buf.as_bytes, 0_u64).to_i32
      min_v = endian.read_le_u32(min_buf.as_bytes, 0_u64).to_i32
      return Ok((maj, min_v))
    end
    return Err(gpu.CUDA_ERROR_NOT_SUPPORTED) if Ffi.null?(@driver.fn_device_get_attr)
    mut maj_buf = Array[UInt8].filled(4_u64, 0_u8)
    mut min_buf = Array[UInt8].filled(4_u64, 0_u8)
    rc1 = trusted(reason: "querying CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR via Ffi.call") do
      Ffi.call[UInt32](@driver.fn_device_get_attr, maj_buf.as_mut_ptr, 75_i32, dev)
    end
    return Err(rc1) if rc1 != gpu.CUDA_SUCCESS
    rc2 = trusted(reason: "querying CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR via Ffi.call") do
      Ffi.call[UInt32](@driver.fn_device_get_attr, min_buf.as_mut_ptr, 76_i32, dev)
    end
    return Err(rc2) if rc2 != gpu.CUDA_SUCCESS
    Ok((endian.read_le_u32(maj_buf.as_bytes, 0_u64).to_i32, endian.read_le_u32(min_buf.as_bytes, 0_u64).to_i32))
  end

  def reply_only(p: Array[UInt8]) -> CudaDispatchReply
    CudaDispatchReply.new(payload: p, pressure_event: None)
  end

  # Zero-copy pinned BulkArena `cuMemcpyHtoD_v2` straight from SHM `BulkArenaSlice.addr`.
  pub def memcpy_htod_raw!(cid: UInt64, dst: UInt64, src_ptr: RawPtr, byte_len: UInt64) -> Array[UInt8]
    return encode_cuda_resp_status(gpu.CUDA_ERROR_NO_DEVICE) if !@driver.available?
    return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) if byte_len > CUDA_MAX_TRANSFER_BYTES
    rc_b = bind_ctx!(cid)
    return encode_cuda_resp_status(rc_b) if rc_b != gpu.CUDA_SUCCESS
    return encode_cuda_resp_status(gpu.CUDA_SUCCESS) if byte_len == 0_u64
    rc = trusted(reason: "zero-copy pinned BulkArena cuMemcpyHtoD_v2(dst, shm_ptr, len)") do
      Ffi.call[UInt32](@driver.fn_memcpy_htod, dst, src_ptr, byte_len)
    end
    encode_cuda_resp_status(rc)
  end

  # Zero-copy pinned BulkArena `cuMemcpyHtoDAsync_v2` (uses 8-slot pinned ring for <=4 MiB non-blocking async DMA,
  # or direct pinned DMA + stream sync for >4 MiB transfers).
  pub def memcpy_htod_async_raw!(cid: UInt64, dst: UInt64, sid: UInt64, src_ptr: RawPtr, byte_len: UInt64) -> Array[UInt8]
    return encode_cuda_resp_status(gpu.CUDA_ERROR_NO_DEVICE) if !@driver.available?
    return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) if byte_len > CUDA_MAX_TRANSFER_BYTES
    rc_b = bind_ctx!(cid)
    return encode_cuda_resp_status(rc_b) if rc_b != gpu.CUDA_SUCCESS
    st_ptr = match resolve_stream_ptr(cid, sid) when Some(p) then p when None then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_HANDLE) end
    return encode_cuda_resp_status(gpu.CUDA_SUCCESS) if byte_len == 0_u64
    if byte_len <= CUDA_PINNED_ASYNC_MAX_BYTES
      match acquire_pinned_ring_slot!(cid, byte_len)
        when Some(s)
          p_dst = @pinned_ring_ptrs[s]
          ev_h = @pinned_ring_events[s]
          rc_async = trusted(reason: "copying pinned BulkArena slice into pinned async ring and issuing cuMemcpyHtoDAsync_v2 + cuEventRecord") do
            ffi.memmove!(cu_ptr_from_u64(p_dst), src_ptr, byte_len)
            r1 = Ffi.call[UInt32](@driver.fn_memcpy_htod_async, dst, cu_ptr_from_u64(p_dst), byte_len, st_ptr)
            if r1 == gpu.CUDA_SUCCESS
              _ = Ffi.call[UInt32](@driver.fn_event_record, cu_ptr_from_u64(ev_h), st_ptr)
            end
            r1
          end
          if rc_async == gpu.CUDA_SUCCESS
            @pinned_ring_busy[s] = true
          end
          return encode_cuda_resp_status(rc_async)
        when None then ()
      end
    end
    rc = trusted(reason: "zero-copy pinned BulkArena cuMemcpyHtoDAsync_v2 + stream sync") do
      r1 = Ffi.call[UInt32](@driver.fn_memcpy_htod_async, dst, src_ptr, byte_len, st_ptr)
      if r1 == gpu.CUDA_SUCCESS
        Ffi.call[UInt32](@driver.fn_stream_synchronize, st_ptr)
      else
        r1
      end
    end
    encode_cuda_resp_status(rc)
  end

  # Lock-free fast-path dispatcher for all 35 non-VRAM-ledger `OP_CUDA_*` opcodes
  # (runs without holding `Locked[VmRegistry]`). Returns `None` ONLY for the 5 VRAM-ledger
  # opcodes (`DEVICE_TOTAL_MEM`, `CTX_DESTROY`, `MEM_GET_INFO`, `MEM_ALLOC`, `MEM_FREE`).
  pub def dispatch_no_vram_op!(
    opcode: UInt16,
    owner_group_id: UInt64,
    payload: Bytes
  ) -> Option[Array[UInt8]]
    if opcode == op.OP_CUDA_DEVICE_TOTAL_MEM || opcode == op.OP_CUDA_CTX_DESTROY ||
       opcode == op.OP_CUDA_MEM_GET_INFO || opcode == op.OP_CUDA_MEM_ALLOC ||
       opcode == op.OP_CUDA_MEM_FREE
      return None
    end
    if !@driver.available?
      return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_NO_DEVICE))
    end
    mut r = codec.BinReader.from_bytes(payload)

    if opcode == op.OP_CUDA_INIT
      flags = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
      rc = trusted(reason: "invoking cuInit(flags) on loaded libcuda.so.1") do
        Ffi.call[UInt32](@driver.fn_init, flags)
      end
      if rc == gpu.CUDA_SUCCESS then @initialized = true end
      return Some(encode_cuda_resp_status(rc))

    elsif opcode == op.OP_CUDA_DEVICE_GET_COUNT
      rc_i = ensure_init!
      if rc_i != gpu.CUDA_SUCCESS then return Some(encode_cuda_resp_i32(rc_i, 0_i32)) end
      mut cnt_buf = Array[UInt8].filled(4_u64, 0_u8)
      rc = trusted(reason: "invoking cuDeviceGetCount(&cnt)") do
        Ffi.call[UInt32](@driver.fn_device_get_count, cnt_buf.as_mut_ptr)
      end
      cnt = endian.read_le_u32(cnt_buf.as_bytes, 0_u64).to_i32
      return Some(encode_cuda_resp_i32(rc, cnt))

    elsif opcode == op.OP_CUDA_DEVICE_GET_NAME
      ord = match r.read_i32! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_name(gpu.CUDA_ERROR_INVALID_VALUE, "")) end
      dev = match resolve_device_handle(ord) when Ok(d) then d when Err(e) then return Some(encode_cuda_resp_name(e, "")) end
      mut name_buf = Array[UInt8].filled(256_u64, 0_u8)
      rc = trusted(reason: "invoking cuDeviceGetName(buf, 256, dev)") do
        Ffi.call[UInt32](@driver.fn_device_get_name, name_buf.as_mut_ptr, 256_i32, dev)
      end
      name_s = if rc == gpu.CUDA_SUCCESS then read_cstr_bytes(name_buf.as_bytes, 256_u64) else "" end
      return Some(encode_cuda_resp_name(rc, name_s))

    elsif opcode == op.OP_CUDA_DEVICE_GET_ATTRIBUTE
      ord = match r.read_i32! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_i32(gpu.CUDA_ERROR_INVALID_VALUE, 0_i32)) end
      attr = match r.read_i32! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_i32(gpu.CUDA_ERROR_INVALID_VALUE, 0_i32)) end
      dev = match resolve_device_handle(ord) when Ok(d) then d when Err(e) then return Some(encode_cuda_resp_i32(e, 0_i32)) end
      mut out_buf = Array[UInt8].filled(4_u64, 0_u8)
      rc = trusted(reason: "invoking cuDeviceGetAttribute(&pi, attrib, dev)") do
        Ffi.call[UInt32](@driver.fn_device_get_attr, out_buf.as_mut_ptr, attr, dev)
      end
      val = endian.read_le_u32(out_buf.as_bytes, 0_u64).to_i32
      return Some(encode_cuda_resp_i32(rc, val))

    elsif opcode == op.OP_CUDA_DEVICE_GET_UUID
      ord = match r.read_i32! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_data(gpu.CUDA_ERROR_INVALID_VALUE, "".as_bytes)) end
      dev = match resolve_device_handle(ord) when Ok(d) then d when Err(e) then return Some(encode_cuda_resp_data(e, "".as_bytes)) end
      mut uuid_buf = Array[UInt8].filled(16_u64, 0_u8)
      rc = trusted(reason: "invoking cuDeviceGetUuid(uuid16, dev)") do
        Ffi.call[UInt32](@driver.fn_device_get_uuid, uuid_buf.as_mut_ptr, dev)
      end
      return Some(encode_cuda_resp_data(rc, uuid_buf.as_bytes))

    elsif opcode == op.OP_CUDA_DEVICE_GET_PCI_BUS_ID
      ord = match r.read_i32! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_name(gpu.CUDA_ERROR_INVALID_VALUE, "")) end
      dev = match resolve_device_handle(ord) when Ok(d) then d when Err(e) then return Some(encode_cuda_resp_name(e, "")) end
      mut bus_buf = Array[UInt8].filled(64_u64, 0_u8)
      rc = trusted(reason: "invoking cuDeviceGetPCIBusId(buf, 64, dev)") do
        Ffi.call[UInt32](@driver.fn_device_get_pci_bus_id, bus_buf.as_mut_ptr, 64_i32, dev)
      end
      bus_s = if rc == gpu.CUDA_SUCCESS then read_cstr_bytes(bus_buf.as_bytes, 64_u64) else "" end
      return Some(encode_cuda_resp_name(rc, bus_s))

    elsif opcode == op.OP_CUDA_CTX_CREATE
      ord = match r.read_i32! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64)) end
      flags = match r.read_u32! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64)) end
      dev = match resolve_device_handle(ord) when Ok(d) then d when Err(e) then return Some(encode_cuda_resp_u64(e, 0_u64)) end
      mut ctx_out = Array[UInt8].filled(8_u64, 0_u8)
      rc = trusted(reason: "invoking cuCtxCreate_v2(&pctx, flags, dev)") do
        Ffi.call[UInt32](@driver.fn_ctx_create, ctx_out.as_mut_ptr, flags, dev)
      end
      if rc != gpu.CUDA_SUCCESS
        return Some(encode_cuda_resp_u64(rc, 0_u64))
      end
      raw_ctx = endian.read_le_u64(ctx_out.as_bytes, 0_u64)
      cid = @next_ctx_id
      @next_ctx_id += 1_u64
      @contexts.push!(CudaCtxEntry.new(ctx_id: cid, raw_ctx: raw_ctx, ordinal: ord, owner_group_id: owner_group_id, alive: true))
      @active_ctx_id = cid
      if @pinned_shm_len == 0_u64 && @pending_shm_len > 0_u64
        _ = try_pin_shm_range!(@pending_shm_addr, @pending_shm_len)
      end
      return Some(encode_cuda_resp_u64(gpu.CUDA_SUCCESS, cid))

    elsif opcode == op.OP_CUDA_CTX_SYNCHRONIZE
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      rc_b = bind_ctx!(cid)
      if rc_b != gpu.CUDA_SUCCESS then return Some(encode_cuda_resp_status(rc_b)) end
      rc = trusted(reason: "invoking cuCtxSynchronize()") do
        Ffi.call[UInt32](@driver.fn_ctx_synchronize)
      end
      return Some(encode_cuda_resp_status(rc))

    elsif opcode == op.OP_CUDA_CTX_GET_LIMIT
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64)) end
      lim = match r.read_u32! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64)) end
      rc_b = bind_ctx!(cid)
      if rc_b != gpu.CUDA_SUCCESS then return Some(encode_cuda_resp_u64(rc_b, 0_u64)) end
      mut val_buf = Array[UInt8].filled(8_u64, 0_u8)
      rc = trusted(reason: "invoking cuCtxGetLimit(&val, limit)") do
        Ffi.call[UInt32](@driver.fn_ctx_get_limit, val_buf.as_mut_ptr, lim)
      end
      return Some(encode_cuda_resp_u64(rc, endian.read_le_u64(val_buf.as_bytes, 0_u64)))

    elsif opcode == op.OP_CUDA_CTX_SET_LIMIT
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      lim = match r.read_u32! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      val = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      rc_b = bind_ctx!(cid)
      if rc_b != gpu.CUDA_SUCCESS then return Some(encode_cuda_resp_status(rc_b)) end
      rc = trusted(reason: "invoking cuCtxSetLimit(limit, val)") do
        Ffi.call[UInt32](@driver.fn_ctx_set_limit, lim, val)
      end
      return Some(encode_cuda_resp_status(rc))

    elsif opcode == op.OP_CUDA_CTX_GET_STREAM_PRIORITY_RANGE
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_i32_pair(gpu.CUDA_ERROR_INVALID_VALUE, 0_i32, 0_i32)) end
      rc_b = bind_ctx!(cid)
      if rc_b != gpu.CUDA_SUCCESS then return Some(encode_cuda_resp_i32_pair(rc_b, 0_i32, 0_i32)) end
      mut lo_buf = Array[UInt8].filled(4_u64, 0_u8)
      mut hi_buf = Array[UInt8].filled(4_u64, 0_u8)
      rc = trusted(reason: "invoking cuCtxGetStreamPriorityRange(&least, &greatest)") do
        Ffi.call[UInt32](@driver.fn_ctx_get_stream_prio_range, lo_buf.as_mut_ptr, hi_buf.as_mut_ptr)
      end
      lo = endian.read_le_u32(lo_buf.as_bytes, 0_u64).to_i32
      hi = endian.read_le_u32(hi_buf.as_bytes, 0_u64).to_i32
      return Some(encode_cuda_resp_i32_pair(rc, lo, hi))

    elsif opcode == op.OP_CUDA_MEMCPY_HTOD
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      dst = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      data = match r.read_bytes_capped!(CUDA_MAX_TRANSFER_BYTES) when Ok(b) then b when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      return Some(memcpy_htod_raw!(cid, dst, data.as_ptr, data.size))

    elsif opcode == op.OP_CUDA_MEMCPY_DTOH
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_data(gpu.CUDA_ERROR_INVALID_VALUE, "".as_bytes)) end
      src = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_data(gpu.CUDA_ERROR_INVALID_VALUE, "".as_bytes)) end
      sz = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_data(gpu.CUDA_ERROR_INVALID_VALUE, "".as_bytes)) end
      if sz > CUDA_MAX_TRANSFER_BYTES then return Some(encode_cuda_resp_data(gpu.CUDA_ERROR_INVALID_VALUE, "".as_bytes)) end
      rc_b = bind_ctx!(cid)
      if rc_b != gpu.CUDA_SUCCESS then return Some(encode_cuda_resp_data(rc_b, "".as_bytes)) end
      if sz == 0_u64 then return Some(encode_cuda_resp_data(gpu.CUDA_SUCCESS, "".as_bytes)) end
      mut resp = Array[UInt8].filled(9_u64 + sz, 0_u8)
      rc = trusted(reason: "zero-copy cuMemcpyDtoH_v2 directly into reply buffer at offset 9") do
        dst_p = ffi.u64_to_ptr(ffi.ptr_to_u64(resp.as_mut_ptr) + 9_u64)
        Ffi.call[UInt32](@driver.fn_memcpy_dtoh, dst_p, src, sz)
      end
      resp[0] = CUDA_RESP_TAG_DATA
      r_le = endian.write_le_u32(rc)
      resp[1] = r_le[0]; resp[2] = r_le[1]; resp[3] = r_le[2]; resp[4] = r_le[3]
      l_le = endian.write_le_u32(sz.to_u32)
      resp[5] = l_le[0]; resp[6] = l_le[1]; resp[7] = l_le[2]; resp[8] = l_le[3]
      return Some(take resp)

    elsif opcode == op.OP_CUDA_MEMCPY_DTOD
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      dst = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      src = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      sz = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      rc_b = bind_ctx!(cid)
      if rc_b != gpu.CUDA_SUCCESS then return Some(encode_cuda_resp_status(rc_b)) end
      rc = trusted(reason: "invoking cuMemcpyDtoD_v2(dst, src, sz)") do
        Ffi.call[UInt32](@driver.fn_memcpy_dtod, dst, src, sz)
      end
      return Some(encode_cuda_resp_status(rc))

    elsif opcode == op.OP_CUDA_MEMCPY_HTOD_ASYNC
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      dst = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      sid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      data = match r.read_bytes_capped!(CUDA_MAX_TRANSFER_BYTES) when Ok(b) then b when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      return Some(memcpy_htod_async_raw!(cid, dst, sid, data.as_ptr, data.size))

    elsif opcode == op.OP_CUDA_MEMCPY_DTOH_ASYNC
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_data(gpu.CUDA_ERROR_INVALID_VALUE, "".as_bytes)) end
      src = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_data(gpu.CUDA_ERROR_INVALID_VALUE, "".as_bytes)) end
      sid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_data(gpu.CUDA_ERROR_INVALID_VALUE, "".as_bytes)) end
      sz = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_data(gpu.CUDA_ERROR_INVALID_VALUE, "".as_bytes)) end
      if sz > CUDA_MAX_TRANSFER_BYTES then return Some(encode_cuda_resp_data(gpu.CUDA_ERROR_INVALID_VALUE, "".as_bytes)) end
      rc_b = bind_ctx!(cid)
      if rc_b != gpu.CUDA_SUCCESS then return Some(encode_cuda_resp_data(rc_b, "".as_bytes)) end
      st_ptr = match resolve_stream_ptr(cid, sid) when Some(p) then p when None then return Some(encode_cuda_resp_data(gpu.CUDA_ERROR_INVALID_HANDLE, "".as_bytes)) end
      if sz == 0_u64 then return Some(encode_cuda_resp_data(gpu.CUDA_SUCCESS, "".as_bytes)) end
      mut resp = Array[UInt8].filled(9_u64 + sz, 0_u8)
      rc = trusted(reason: "zero-copy cuMemcpyDtoHAsync_v2 + stream sync directly into reply buffer at offset 9") do
        dst_p = ffi.u64_to_ptr(ffi.ptr_to_u64(resp.as_mut_ptr) + 9_u64)
        r1 = Ffi.call[UInt32](@driver.fn_memcpy_dtoh_async, dst_p, src, sz, st_ptr)
        if r1 == gpu.CUDA_SUCCESS
          Ffi.call[UInt32](@driver.fn_stream_synchronize, st_ptr)
        else
          r1
        end
      end
      resp[0] = CUDA_RESP_TAG_DATA
      r_le = endian.write_le_u32(rc)
      resp[1] = r_le[0]; resp[2] = r_le[1]; resp[3] = r_le[2]; resp[4] = r_le[3]
      l_le = endian.write_le_u32(sz.to_u32)
      resp[5] = l_le[0]; resp[6] = l_le[1]; resp[7] = l_le[2]; resp[8] = l_le[3]
      return Some(take resp)

    elsif opcode == op.OP_CUDA_MEMCPY_DTOD_ASYNC
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      dst = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      src = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      sid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      sz = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      rc_b = bind_ctx!(cid)
      if rc_b != gpu.CUDA_SUCCESS then return Some(encode_cuda_resp_status(rc_b)) end
      st_ptr = match resolve_stream_ptr(cid, sid) when Some(p) then p when None then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_HANDLE)) end
      rc = trusted(reason: "invoking cuMemcpyDtoDAsync_v2(dst, src, sz, stream)") do
        Ffi.call[UInt32](@driver.fn_memcpy_dtod_async, dst, src, sz, st_ptr)
      end
      return Some(encode_cuda_resp_status(rc))

    elsif opcode == op.OP_CUDA_MEMSET_D8
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      dst = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      val = match r.read_u8! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      cnt = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      rc_b = bind_ctx!(cid)
      if rc_b != gpu.CUDA_SUCCESS then return Some(encode_cuda_resp_status(rc_b)) end
      rc = trusted(reason: "invoking cuMemsetD8_v2(dst, val, cnt)") do
        Ffi.call[UInt32](@driver.fn_memset_d8, dst, val, cnt)
      end
      return Some(encode_cuda_resp_status(rc))

    elsif opcode == op.OP_CUDA_MEMSET_D32
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      dst = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      val = match r.read_u32! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      cnt = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      if cnt > CUDA_MAX_MEMSET_D32_COUNT then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      _ = cuda_memset_d32_bytes(cnt)
      rc_b = bind_ctx!(cid)
      if rc_b != gpu.CUDA_SUCCESS then return Some(encode_cuda_resp_status(rc_b)) end
      rc = trusted(reason: "invoking cuMemsetD32_v2(dst, val, cnt)") do
        Ffi.call[UInt32](@driver.fn_memset_d32, dst, val, cnt)
      end
      return Some(encode_cuda_resp_status(rc))

    elsif opcode == op.OP_CUDA_MODULE_LOAD_DATA
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64)) end
      img = match r.read_bytes_capped!(CUDA_MAX_MODULE_BYTES) when Ok(b) then b when Err(_) then return Some(encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64)) end
      if img.size == 0_u64 then return Some(encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64)) end
      rc_b = bind_ctx!(cid)
      if rc_b != gpu.CUDA_SUCCESS then return Some(encode_cuda_resp_u64(rc_b, 0_u64)) end
      mut img_buf = Array[UInt8].filled(img.size + 1_u64, 0_u8)
      trusted(reason: "bulk-copying CUDA module image into NUL-terminated buffer") do
        ffi.memmove!(img_buf.as_mut_ptr, img.as_ptr, img.size)
      end
      mut mod_out = Array[UInt8].filled(8_u64, 0_u8)
      rc = if !Ffi.null?(@driver.fn_module_load_data_ex)
        trusted(reason: "invoking cuModuleLoadDataEx(&mod, img_buf, 0, NULL, NULL) via Ffi.call") do
          Ffi.call[UInt32](@driver.fn_module_load_data_ex, mod_out.as_mut_ptr, img_buf.as_ptr, 0_u32, Ffi.null, Ffi.null)
        end
      elsif !Ffi.null?(@driver.fn_module_load_data)
        trusted(reason: "invoking cuModuleLoadData(&mod, img_buf) via Ffi.call") do
          Ffi.call[UInt32](@driver.fn_module_load_data, mod_out.as_mut_ptr, img_buf.as_ptr)
        end
      else
        gpu.CUDA_ERROR_NOT_SUPPORTED
      end
      if rc != gpu.CUDA_SUCCESS
        return Some(encode_cuda_resp_u64(rc, 0_u64))
      end
      raw_mod = endian.read_le_u64(mod_out.as_bytes, 0_u64)
      mid = @next_mod_id
      @next_mod_id += 1_u64
      @modules.push!(CudaModuleEntry.new(module_id: mid, ctx_id: cid, raw_module: raw_mod, owner_group_id: owner_group_id, alive: true))
      return Some(encode_cuda_resp_u64(gpu.CUDA_SUCCESS, mid))

    elsif opcode == op.OP_CUDA_MODULE_UNLOAD
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      mid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      rc_b = bind_ctx!(cid)
      if rc_b != gpu.CUDA_SUCCESS then return Some(encode_cuda_resp_status(rc_b)) end
      for i in 0_u64...@modules.size.to_u64
        if @modules[i].alive && @modules[i].ctx_id == cid && @modules[i].module_id == mid
          raw_mod = @modules[i].raw_module
          @modules[i].alive = false
          for fi in 0_u64...@funcs.size.to_u64
            if @funcs[fi].module_id == mid then @funcs[fi].alive = false end
          end
          rc = trusted(reason: "invoking cuModuleUnload(mod)") do
            Ffi.call[UInt32](@driver.fn_module_unload, cu_ptr_from_u64(raw_mod))
          end
          return Some(encode_cuda_resp_status(rc))
        end
      end
      return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_HANDLE))

    elsif opcode == op.OP_CUDA_MODULE_GET_FUNCTION
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64)) end
      mid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64)) end
      fname = match r.read_str_capped!(512_u64) when Ok(s) then s when Err(_) then return Some(encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64)) end
      rc_b = bind_ctx!(cid)
      if rc_b != gpu.CUDA_SUCCESS then return Some(encode_cuda_resp_u64(rc_b, 0_u64)) end
      mut raw_mod: UInt64 = 0_u64
      mut found = false
      for i in 0_u64...@modules.size.to_u64
        if @modules[i].alive && @modules[i].ctx_id == cid && @modules[i].module_id == mid
          raw_mod = @modules[i].raw_module
          found = true
          break
        end
      end
      if !found then return Some(encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_HANDLE, 0_u64)) end
      mut name_c = Array[UInt8].with_capacity(fname.size.to_u64 + 1_u64)
      for ni in 0...fname.size
        name_c.push!(fname.byte_at(ni))
      end
      name_c.push!(0_u8)
      mut fn_out = Array[UInt8].filled(8_u64, 0_u8)
      rc = trusted(reason: "invoking cuModuleGetFunction(&hfunc, hmod, name)") do
        Ffi.call[UInt32](@driver.fn_module_get_function, fn_out.as_mut_ptr, cu_ptr_from_u64(raw_mod), name_c.as_ptr)
      end
      if rc != gpu.CUDA_SUCCESS
        return Some(encode_cuda_resp_u64(rc, 0_u64))
      end
      raw_fn = endian.read_le_u64(fn_out.as_bytes, 0_u64)
      fid = @next_func_id
      @next_func_id += 1_u64
      @funcs.push!(CudaFuncEntry.new(func_id: fid, ctx_id: cid, module_id: mid, raw_func: raw_fn, alive: true))
      return Some(encode_cuda_resp_u64(gpu.CUDA_SUCCESS, fid))

    elsif opcode == op.OP_CUDA_FUNC_GET_PARAM_INFO
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_param_info(gpu.CUDA_ERROR_INVALID_VALUE, Array[UInt32].new, Array[UInt32].new)) end
      fid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_param_info(gpu.CUDA_ERROR_INVALID_VALUE, Array[UInt32].new, Array[UInt32].new)) end
      rc_b = bind_ctx!(cid)
      if rc_b != gpu.CUDA_SUCCESS then return Some(encode_cuda_resp_param_info(rc_b, Array[UInt32].new, Array[UInt32].new)) end
      fn_ptr = match resolve_func_ptr(cid, fid) when Some(p) then p when None then return Some(encode_cuda_resp_param_info(gpu.CUDA_ERROR_INVALID_HANDLE, Array[UInt32].new, Array[UInt32].new)) end
      if Ffi.null?(@driver.fn_func_get_param_info)
        return Some(encode_cuda_resp_param_info(gpu.CUDA_ERROR_NOT_SUPPORTED, Array[UInt32].new, Array[UInt32].new))
      end
      mut offs = Array[UInt32].new
      mut szs = Array[UInt32].new
      mut off_buf = Array[UInt8].filled(8_u64, 0_u8)
      mut sz_buf = Array[UInt8].filled(8_u64, 0_u8)
      for pidx in 0_u64...CUDA_MAX_KERNEL_PARAMS
        rc_p = trusted(reason: "invoking cuFuncGetParamInfo(func, idx, &offset, &size)") do
          Ffi.call[UInt32](@driver.fn_func_get_param_info, fn_ptr, pidx, off_buf.as_mut_ptr, sz_buf.as_mut_ptr)
        end
        break if rc_p != gpu.CUDA_SUCCESS
        offs.push!(endian.read_le_u64(off_buf.as_bytes, 0_u64).to_u32)
        szs.push!(endian.read_le_u64(sz_buf.as_bytes, 0_u64).to_u32)
      end
      return Some(encode_cuda_resp_param_info(gpu.CUDA_SUCCESS, offs, szs))

    elsif opcode == op.OP_CUDA_LAUNCH_KERNEL
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      fid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      gx = match r.read_u32! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      gy = match r.read_u32! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      gz = match r.read_u32! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      bx = match r.read_u32! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      by = match r.read_u32! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      bz = match r.read_u32! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      smem = match r.read_u32! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      sid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      if !cuda_launch_dims_valid?(gx, gy, gz, bx, by, bz)
        return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE))
      end
      p_cnt = match r.read_u32! when Ok(v) then v.to_u64 when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      if !cuda_param_count_valid?(p_cnt)
        return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE))
      end
      @launch_flat_params.clear!
      @launch_offsets.clear!
      for pi in 0_u64...p_cnt
        pb = match r.read_bytes_capped!(4096_u64) when Ok(b) then b when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
        while (@launch_flat_params.size.to_u64 % 8_u64) != 0_u64
          @launch_flat_params.push!(0_u8)
        end
        @launch_offsets.push!(@launch_flat_params.size.to_u64)
        for pj in 0_u64...pb.size
          @launch_flat_params.push!(pb[pj])
        end
        if pb.size == 0_u64
          @launch_flat_params.push!(0_u8)
        end
      end
      extra_slice = match r.read_bytes_capped!(CUDA_MAX_EXTRA_BYTES) when Ok(b) then b when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end

      rc_b = bind_ctx!(cid)
      if rc_b != gpu.CUDA_SUCCESS then return Some(encode_cuda_resp_status(rc_b)) end
      fn_ptr = match resolve_func_ptr(cid, fid) when Some(p) then p when None then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_HANDLE)) end
      st_ptr = match resolve_stream_ptr(cid, sid) when Some(p) then p when None then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_HANDLE)) end

      if extra_slice.size > 0_u64
        mut extra_sz_box = Array[UInt8].filled(8_u64, 0_u8)
        write_u64_at!(mut extra_sz_box, 0_u64, extra_slice.size)
        mut cfg_ptrs = Array[UInt8].filled(40_u64, 0_u8)
        write_u64_at!(mut cfg_ptrs, 0_u64, 1_u64)
        write_u64_at!(mut cfg_ptrs, 8_u64, ffi.ptr_to_u64(extra_slice.as_ptr))
        write_u64_at!(mut cfg_ptrs, 16_u64, 2_u64)
        write_u64_at!(mut cfg_ptrs, 24_u64, ffi.ptr_to_u64(extra_sz_box.as_ptr))
        write_u64_at!(mut cfg_ptrs, 32_u64, 0_u64)
        rc = trusted(reason: "invoking cuLaunchKernel with zero-copy CU_LAUNCH_PARAM_BUFFER_POINTER extra config") do
          Ffi.call[UInt32](
            @driver.fn_launch_kernel, fn_ptr, gx, gy, gz, bx, by, bz, smem, st_ptr, Ffi.null, cfg_ptrs.as_mut_ptr
          )
        end
        return Some(encode_cuda_resp_status(rc))
      else
        need_pt = if p_cnt > 0_u64 then p_cnt * 8_u64 else 8_u64 end
        if @launch_ptr_table.size.to_u64 < need_pt
          @launch_ptr_table = Array[UInt8].filled(need_pt, 0_u8)
        end
        if p_cnt > 0_u64
          base_u64 = ffi.ptr_to_u64(@launch_flat_params.as_ptr)
          for ti in 0_u64...p_cnt
            write_u64_at!(mut @launch_ptr_table, ti * 8_u64, base_u64 + @launch_offsets[ti])
          end
        end
        kparams_ptr = if p_cnt > 0_u64 then @launch_ptr_table.as_mut_ptr else Ffi.null end
        rc = trusted(reason: "invoking cuLaunchKernel with reusable packed kernelParams array") do
          Ffi.call[UInt32](
            @driver.fn_launch_kernel, fn_ptr, gx, gy, gz, bx, by, bz, smem, st_ptr, kparams_ptr, Ffi.null
          )
        end
        return Some(encode_cuda_resp_status(rc))
      end

    elsif opcode == op.OP_CUDA_STREAM_CREATE
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64)) end
      flags = match r.read_u32! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64)) end
      rc_b = bind_ctx!(cid)
      if rc_b != gpu.CUDA_SUCCESS then return Some(encode_cuda_resp_u64(rc_b, 0_u64)) end
      mut st_out = Array[UInt8].filled(8_u64, 0_u8)
      rc = trusted(reason: "invoking cuStreamCreate(&stream, flags)") do
        Ffi.call[UInt32](@driver.fn_stream_create, st_out.as_mut_ptr, flags)
      end
      if rc != gpu.CUDA_SUCCESS then return Some(encode_cuda_resp_u64(rc, 0_u64)) end
      raw_st = endian.read_le_u64(st_out.as_bytes, 0_u64)
      sid = @next_stream_id
      @next_stream_id += 1_u64
      @streams.push!(CudaStreamEntry.new(stream_id: sid, ctx_id: cid, raw_stream: raw_st, owner_group_id: owner_group_id, alive: true))
      return Some(encode_cuda_resp_u64(gpu.CUDA_SUCCESS, sid))

    elsif opcode == op.OP_CUDA_STREAM_DESTROY
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      sid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      rc_b = bind_ctx!(cid)
      if rc_b != gpu.CUDA_SUCCESS then return Some(encode_cuda_resp_status(rc_b)) end
      for i in 0_u64...@streams.size.to_u64
        if @streams[i].alive && @streams[i].ctx_id == cid && @streams[i].stream_id == sid
          raw_st = @streams[i].raw_stream
          @streams[i].alive = false
          rc = trusted(reason: "invoking cuStreamDestroy_v2(stream)") do
            Ffi.call[UInt32](@driver.fn_stream_destroy, cu_ptr_from_u64(raw_st))
          end
          return Some(encode_cuda_resp_status(rc))
        end
      end
      return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_HANDLE))

    elsif opcode == op.OP_CUDA_STREAM_SYNCHRONIZE
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      sid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      rc_b = bind_ctx!(cid)
      if rc_b != gpu.CUDA_SUCCESS then return Some(encode_cuda_resp_status(rc_b)) end
      st_ptr = match resolve_stream_ptr(cid, sid) when Some(p) then p when None then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_HANDLE)) end
      rc = trusted(reason: "invoking cuStreamSynchronize(stream)") do
        Ffi.call[UInt32](@driver.fn_stream_synchronize, st_ptr)
      end
      return Some(encode_cuda_resp_status(rc))

    elsif opcode == op.OP_CUDA_STREAM_QUERY
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      sid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      rc_b = bind_ctx!(cid)
      if rc_b != gpu.CUDA_SUCCESS then return Some(encode_cuda_resp_status(rc_b)) end
      st_ptr = match resolve_stream_ptr(cid, sid) when Some(p) then p when None then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_HANDLE)) end
      rc = trusted(reason: "invoking cuStreamQuery(stream)") do
        Ffi.call[UInt32](@driver.fn_stream_query, st_ptr)
      end
      return Some(encode_cuda_resp_status(rc))

    elsif opcode == op.OP_CUDA_STREAM_WAIT_EVENT
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      sid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      eid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      flags = match r.read_u32! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      rc_b = bind_ctx!(cid)
      if rc_b != gpu.CUDA_SUCCESS then return Some(encode_cuda_resp_status(rc_b)) end
      st_ptr = match resolve_stream_ptr(cid, sid) when Some(p) then p when None then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_HANDLE)) end
      ev_ptr = match resolve_event_ptr(cid, eid) when Some(p) then p when None then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_HANDLE)) end
      rc = trusted(reason: "invoking cuStreamWaitEvent(stream, event, flags)") do
        Ffi.call[UInt32](@driver.fn_stream_wait_event, st_ptr, ev_ptr, flags)
      end
      return Some(encode_cuda_resp_status(rc))

    elsif opcode == op.OP_CUDA_EVENT_CREATE
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64)) end
      flags = match r.read_u32! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64)) end
      rc_b = bind_ctx!(cid)
      if rc_b != gpu.CUDA_SUCCESS then return Some(encode_cuda_resp_u64(rc_b, 0_u64)) end
      mut ev_out = Array[UInt8].filled(8_u64, 0_u8)
      rc = trusted(reason: "invoking cuEventCreate(&event, flags)") do
        Ffi.call[UInt32](@driver.fn_event_create, ev_out.as_mut_ptr, flags)
      end
      if rc != gpu.CUDA_SUCCESS then return Some(encode_cuda_resp_u64(rc, 0_u64)) end
      raw_ev = endian.read_le_u64(ev_out.as_bytes, 0_u64)
      eid = @next_event_id
      @next_event_id += 1_u64
      @events_tbl.push!(CudaEventEntry.new(event_id: eid, ctx_id: cid, raw_event: raw_ev, owner_group_id: owner_group_id, alive: true))
      return Some(encode_cuda_resp_u64(gpu.CUDA_SUCCESS, eid))

    elsif opcode == op.OP_CUDA_EVENT_DESTROY
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      eid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      rc_b = bind_ctx!(cid)
      if rc_b != gpu.CUDA_SUCCESS then return Some(encode_cuda_resp_status(rc_b)) end
      for i in 0_u64...@events_tbl.size.to_u64
        if @events_tbl[i].alive && @events_tbl[i].ctx_id == cid && @events_tbl[i].event_id == eid
          raw_ev = @events_tbl[i].raw_event
          @events_tbl[i].alive = false
          rc = trusted(reason: "invoking cuEventDestroy_v2(event)") do
            Ffi.call[UInt32](@driver.fn_event_destroy, cu_ptr_from_u64(raw_ev))
          end
          return Some(encode_cuda_resp_status(rc))
        end
      end
      return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_HANDLE))

    elsif opcode == op.OP_CUDA_EVENT_RECORD
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      eid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      sid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      rc_b = bind_ctx!(cid)
      if rc_b != gpu.CUDA_SUCCESS then return Some(encode_cuda_resp_status(rc_b)) end
      ev_ptr = match resolve_event_ptr(cid, eid) when Some(p) then p when None then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_HANDLE)) end
      st_ptr = match resolve_stream_ptr(cid, sid) when Some(p) then p when None then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_HANDLE)) end
      rc = trusted(reason: "invoking cuEventRecord(event, stream)") do
        Ffi.call[UInt32](@driver.fn_event_record, ev_ptr, st_ptr)
      end
      return Some(encode_cuda_resp_status(rc))

    elsif opcode == op.OP_CUDA_EVENT_SYNCHRONIZE
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      eid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      rc_b = bind_ctx!(cid)
      if rc_b != gpu.CUDA_SUCCESS then return Some(encode_cuda_resp_status(rc_b)) end
      ev_ptr = match resolve_event_ptr(cid, eid) when Some(p) then p when None then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_HANDLE)) end
      rc = trusted(reason: "invoking cuEventSynchronize(event)") do
        Ffi.call[UInt32](@driver.fn_event_synchronize, ev_ptr)
      end
      return Some(encode_cuda_resp_status(rc))

    elsif opcode == op.OP_CUDA_EVENT_QUERY
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      eid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      rc_b = bind_ctx!(cid)
      if rc_b != gpu.CUDA_SUCCESS then return Some(encode_cuda_resp_status(rc_b)) end
      ev_ptr = match resolve_event_ptr(cid, eid) when Some(p) then p when None then return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_HANDLE)) end
      rc = trusted(reason: "invoking cuEventQuery(event)") do
        Ffi.call[UInt32](@driver.fn_event_query, ev_ptr)
      end
      return Some(encode_cuda_resp_status(rc))

    elsif opcode == op.OP_CUDA_EVENT_ELAPSED_TIME
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_f32_bits(gpu.CUDA_ERROR_INVALID_VALUE, 0_u32)) end
      s_eid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_f32_bits(gpu.CUDA_ERROR_INVALID_VALUE, 0_u32)) end
      e_eid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(encode_cuda_resp_f32_bits(gpu.CUDA_ERROR_INVALID_VALUE, 0_u32)) end
      rc_b = bind_ctx!(cid)
      if rc_b != gpu.CUDA_SUCCESS then return Some(encode_cuda_resp_f32_bits(rc_b, 0_u32)) end
      s_ptr = match resolve_event_ptr(cid, s_eid) when Some(p) then p when None then return Some(encode_cuda_resp_f32_bits(gpu.CUDA_ERROR_INVALID_HANDLE, 0_u32)) end
      e_ptr = match resolve_event_ptr(cid, e_eid) when Some(p) then p when None then return Some(encode_cuda_resp_f32_bits(gpu.CUDA_ERROR_INVALID_HANDLE, 0_u32)) end
      mut ms_buf = Array[UInt8].filled(4_u64, 0_u8)
      rc = trusted(reason: "invoking cuEventElapsedTime(&ms, start, end)") do
        Ffi.call[UInt32](@driver.fn_event_elapsed_time, ms_buf.as_mut_ptr, s_ptr, e_ptr)
      end
      bits = endian.read_le_u32(ms_buf.as_bytes, 0_u64)
      return Some(encode_cuda_resp_f32_bits(rc, bits))

    else
      return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_NOT_SUPPORTED))
    end
  end

  # Dispatches ALL 40 `OP_CUDA_*` (`0x0A01..=0x0A28`) opcodes onto real `libcuda.so.1`
  # with exact `helios-proto/src/cuda.rs` request decoding & canonical `0..=8` responses.
  pub def dispatch_op!(
    opcode: UInt16,
    vm_id: StrView,
    owner_group_id: UInt64,
    payload: Bytes,
    mut vram: ledger.HeliosVramLedger,
    sb: Option[shm_layout.StatusBlockView]
  ) -> CudaDispatchReply
    match dispatch_no_vram_op!(opcode, owner_group_id, payload)
      when Some(p) then return reply_only(p)
      when None    then ()
    end

    if !@driver.available?
      return reply_only(encode_cuda_resp_status(gpu.CUDA_ERROR_NO_DEVICE))
    end

    mut r = codec.BinReader.from_bytes(payload)

    if opcode == op.OP_CUDA_DEVICE_TOTAL_MEM
      ord = match r.read_i32! when Ok(v) then v when Err(_) then return reply_only(encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64)) end
      dev = match resolve_device_handle(ord) when Ok(d) then d when Err(e) then return reply_only(encode_cuda_resp_u64(e, 0_u64)) end
      mut mem_buf = Array[UInt8].filled(8_u64, 0_u8)
      rc = trusted(reason: "invoking cuDeviceTotalMem_v2(&bytes, dev)") do
        Ffi.call[UInt32](@driver.fn_device_total_mem, mem_buf.as_mut_ptr, dev)
      end
      phys_total = endian.read_le_u64(mem_buf.as_bytes, 0_u64)
      reported = match vram.snapshot(vm_id)
        when Some(snap)
          if snap.hard_limit_bytes > 0_u64 && snap.hard_limit_bytes < phys_total
            snap.hard_limit_bytes
          else
            phys_total
          end
        when None then phys_total
      end
      return reply_only(encode_cuda_resp_u64(rc, reported))

    elsif opcode == op.OP_CUDA_CTX_DESTROY
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return reply_only(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      for i in 0_u64...@contexts.size.to_u64
        if @contexts[i].alive && @contexts[i].ctx_id == cid
          if @pinned_ring_ctx_id == cid
            destroy_pinned_ring!
          end
          raw_ctx = @contexts[i].raw_ctx
          @contexts[i].alive = false
          if @active_ctx_id == cid
            @active_ctx_id = 0_u64
          end
          for ai in 0_u64...@allocs.size.to_u64
            if @allocs[ai].alive && @allocs[ai].ctx_id == cid
              @allocs[ai].alive = false
              _ = vram.release!(vm_id, @allocs[ai].size)
            end
          end
          for mi in 0_u64...@modules.size.to_u64
            if @modules[mi].ctx_id == cid then @modules[mi].alive = false end
          end
          for fi in 0_u64...@funcs.size.to_u64
            if @funcs[fi].ctx_id == cid then @funcs[fi].alive = false end
          end
          for si in 0_u64...@streams.size.to_u64
            if @streams[si].ctx_id == cid then @streams[si].alive = false end
          end
          for ei in 0_u64...@events_tbl.size.to_u64
            if @events_tbl[ei].ctx_id == cid then @events_tbl[ei].alive = false end
          end
          match sb
            when Some(sv) then _ = vram.mirror_to_status_block(vm_id, sv)
            when None     then ()
          end
          rc = trusted(reason: "invoking cuCtxDestroy_v2(ctx)") do
            Ffi.call[UInt32](@driver.fn_ctx_destroy, cu_ptr_from_u64(raw_ctx))
          end
          return reply_only(encode_cuda_resp_status(rc))
        end
      end
      return reply_only(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_HANDLE))

    elsif opcode == op.OP_CUDA_MEM_GET_INFO
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return reply_only(encode_cuda_resp_mem_info(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64, 0_u64)) end
      rc_b = bind_ctx!(cid)
      if rc_b != gpu.CUDA_SUCCESS then return reply_only(encode_cuda_resp_mem_info(rc_b, 0_u64, 0_u64)) end
      mut free_buf = Array[UInt8].filled(8_u64, 0_u8)
      mut tot_buf = Array[UInt8].filled(8_u64, 0_u8)
      rc = trusted(reason: "invoking cuMemGetInfo_v2(&free, &total)") do
        Ffi.call[UInt32](@driver.fn_mem_get_info, free_buf.as_mut_ptr, tot_buf.as_mut_ptr)
      end
      phys_free = endian.read_le_u64(free_buf.as_bytes, 0_u64)
      phys_tot = endian.read_le_u64(tot_buf.as_bytes, 0_u64)
      match vram.snapshot(vm_id)
        when Some(snap)
          if snap.hard_limit_bytes > 0_u64
            vm_tot = if snap.hard_limit_bytes < phys_tot then snap.hard_limit_bytes else phys_tot end
            vm_rem = if snap.used_bytes < vm_tot then vm_tot - snap.used_bytes else 0_u64 end
            vm_free = if vm_rem < phys_free then vm_rem else phys_free end
            return reply_only(encode_cuda_resp_mem_info(rc, vm_free, vm_tot))
          end
        when None then ()
      end
      return reply_only(encode_cuda_resp_mem_info(rc, phys_free, phys_tot))

    elsif opcode == op.OP_CUDA_MEM_ALLOC
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return reply_only(encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64)) end
      bytes = match r.read_u64! when Ok(v) then v when Err(_) then return reply_only(encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64)) end
      if !cuda_alloc_bytes_valid?(bytes, CUDA_MAX_ALLOC_BYTES)
        return reply_only(encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64))
      end
      rc_b = bind_ctx!(cid)
      if rc_b != gpu.CUDA_SUCCESS then return reply_only(encode_cuda_resp_u64(rc_b, 0_u64)) end
      outcome = match vram.try_reserve!(vm_id, bytes)
        when Ok(o)  then o
        when Err(_) then return reply_only(encode_cuda_resp_u64(gpu.CUDA_ERROR_OUT_OF_MEMORY, 0_u64))
      end
      mut dptr_buf = Array[UInt8].filled(8_u64, 0_u8)
      rc = trusted(reason: "invoking cuMemAlloc_v2(&dptr, bytes)") do
        Ffi.call[UInt32](@driver.fn_mem_alloc, dptr_buf.as_mut_ptr, bytes)
      end
      if rc != gpu.CUDA_SUCCESS
        _ = vram.release!(vm_id, bytes)
        return reply_only(encode_cuda_resp_u64(rc, 0_u64))
      end
      dptr = endian.read_le_u64(dptr_buf.as_bytes, 0_u64)
      @allocs.push!(CudaAllocEntry.new(ctx_id: cid, device_ptr: dptr, size: bytes, owner_group_id: owner_group_id, alive: true))
      match sb
        when Some(sv) then _ = vram.mirror_to_status_block(vm_id, sv)
        when None     then ()
      end
      return CudaDispatchReply.new(payload: encode_cuda_resp_u64(gpu.CUDA_SUCCESS, dptr), pressure_event: outcome.pressure_event)

    elsif opcode == op.OP_CUDA_MEM_FREE
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return reply_only(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      dptr = match r.read_u64! when Ok(v) then v when Err(_) then return reply_only(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      rc_b = bind_ctx!(cid)
      if rc_b != gpu.CUDA_SUCCESS then return reply_only(encode_cuda_resp_status(rc_b)) end
      for i in 0_u64...@allocs.size.to_u64
        if @allocs[i].alive && @allocs[i].ctx_id == cid && @allocs[i].device_ptr == dptr
          sz = @allocs[i].size
          @allocs[i].alive = false
          rc = trusted(reason: "invoking cuMemFree_v2(dptr)") do
            Ffi.call[UInt32](@driver.fn_mem_free, dptr)
          end
          _ = vram.release!(vm_id, sz)
          match sb
            when Some(sv) then _ = vram.mirror_to_status_block(vm_id, sv)
            when None     then ()
          end
          return reply_only(encode_cuda_resp_status(rc))
        end
      end
      return reply_only(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_HANDLE))

    else
      return reply_only(encode_cuda_resp_status(gpu.CUDA_ERROR_NOT_SUPPORTED))
    end
  end

  # Reclaims all live GPU allocations, modules, streams, events, and contexts belonging
  # to `owner_group_id` on guest client disconnect, freeing real GPU VRAM and ledger quotas.
  pub def reclaim_owner_group!(
    vm_id: StrView,
    owner_group_id: UInt64,
    mut vram: ledger.HeliosVramLedger,
    sb: Option[shm_layout.StatusBlockView]
  ) -> UInt64
    mut reclaimed: UInt64 = 0_u64
    mut freed_bytes: UInt64 = 0_u64
    for ai in 0_u64...@allocs.size.to_u64
      if @allocs[ai].alive && @allocs[ai].owner_group_id == owner_group_id
        cid = @allocs[ai].ctx_id
        dptr = @allocs[ai].device_ptr
        sz = @allocs[ai].size
        @allocs[ai].alive = false
        if @driver.available? && bind_ctx!(cid) == gpu.CUDA_SUCCESS
          trusted(reason: "freeing leaked CUDA allocation on owner_group reclaim") do
            _ = Ffi.call[UInt32](@driver.fn_mem_free, dptr)
          end
        end
        freed_bytes += sz
        reclaimed += 1_u64
      end
    end
    for ci in 0_u64...@contexts.size.to_u64
      if @contexts[ci].alive && @contexts[ci].owner_group_id == owner_group_id
        cid = @contexts[ci].ctx_id
        if @pinned_ring_ctx_id == cid
          destroy_pinned_ring!
        end
        raw_ctx = @contexts[ci].raw_ctx
        @contexts[ci].alive = false
        if @active_ctx_id == cid
          @active_ctx_id = 0_u64
        end
        for mi in 0_u64...@modules.size.to_u64
          if @modules[mi].ctx_id == cid then @modules[mi].alive = false end
        end
        for fi in 0_u64...@funcs.size.to_u64
          if @funcs[fi].ctx_id == cid then @funcs[fi].alive = false end
        end
        for si in 0_u64...@streams.size.to_u64
          if @streams[si].ctx_id == cid then @streams[si].alive = false end
        end
        for ei in 0_u64...@events_tbl.size.to_u64
          if @events_tbl[ei].ctx_id == cid then @events_tbl[ei].alive = false end
        end
        if @driver.available?
          trusted(reason: "destroying leaked CUDA context on owner_group reclaim") do
            _ = Ffi.call[UInt32](@driver.fn_ctx_destroy, cu_ptr_from_u64(raw_ctx))
          end
        end
        reclaimed += 1_u64
      end
    end
    if freed_bytes > 0_u64
      _ = vram.release!(vm_id, freed_bytes)
      match sb
        when Some(sv) then _ = vram.mirror_to_status_block(vm_id, sv)
        when None     then ()
      end
    end
    reclaimed
  end

  # Deterministically frees every live CUDA allocation, destroys all contexts, and closes `libcuda.so.1`.
  pub def teardown!(
    vm_id: StrView,
    mut vram: ledger.HeliosVramLedger,
    sb: Option[shm_layout.StatusBlockView]
  )
    destroy_pinned_ring!
    unregister_pinned_shm!
    @active_ctx_id = 0_u64
    mut freed_bytes: UInt64 = 0_u64
    for ai in 0_u64...@allocs.size.to_u64
      if @allocs[ai].alive
        cid = @allocs[ai].ctx_id
        dptr = @allocs[ai].device_ptr
        freed_bytes += @allocs[ai].size
        @allocs[ai].alive = false
        if @driver.available? && bind_ctx!(cid) == gpu.CUDA_SUCCESS
          trusted(reason: "freeing CUDA allocation on session teardown") do
            _ = Ffi.call[UInt32](@driver.fn_mem_free, dptr)
          end
        end
      end
    end
    for ci in 0_u64...@contexts.size.to_u64
      if @contexts[ci].alive
        raw_ctx = @contexts[ci].raw_ctx
        @contexts[ci].alive = false
        if @driver.available?
          trusted(reason: "destroying CUDA context on session teardown") do
            _ = Ffi.call[UInt32](@driver.fn_ctx_destroy, cu_ptr_from_u64(raw_ctx))
          end
        end
      end
    end
    if freed_bytes > 0_u64
      _ = vram.release!(vm_id, freed_bytes)
      match sb
        when Some(sv) then _ = vram.mirror_to_status_block(vm_id, sv)
        when None     then ()
      end
    end
    @driver.close!
  end
end

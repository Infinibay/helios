# Helios CUDA Driver API Shim — Exported Freestanding C-ABI (`cu*`) Test Suite

module HeliosCudaIcdAbiTest

import std.test as test
import src.cuda_core as cc
import src.cuda_abi as abi

def make_cstr(s: StrView) -> Array[UInt8]
  mut out = Array[UInt8].with_capacity((s.size + 1).to_size)
  i = 0
  while i < s.size
    out.push!(s.byte_at(i))
    i += 1
  end
  out.push!(0_u8)
  out
end

def test_cuda_abi_exports_and_proc_address!
  test.eq!(abi.helios_cuda_reset_shim, cc.CUDA_SUCCESS)
  test.eq!(abi.helios_cuda_configure_shim(2_i32, 25769803776_u64, 8_i32, 6_i32), cc.CUDA_SUCCESS)

  # Before cuInit -> CUDA_ERROR_NOT_INITIALIZED
  cnt: Int32 = 0_i32
  test.eq!(abi.cu_device_get_count(Mem.addr_of(mut cnt)), cc.CUDA_ERROR_NOT_INITIALIZED)

  # Driver version works even before cuInit (CUDA spec)
  drv_ver: Int32 = 0_i32
  test.eq!(abi.cu_driver_get_version(Mem.addr_of(mut drv_ver)), cc.CUDA_SUCCESS)
  test.eq!(drv_ver, cc.HELIOS_CUDA_DRIVER_VERSION)

  # cuInit rejects non-zero flags, succeeds on 0
  test.eq!(abi.cu_init(1_u32), cc.CUDA_ERROR_INVALID_VALUE)
  test.eq!(abi.cu_init(0_u32), cc.CUDA_SUCCESS)

  # Device enumeration & attributes
  test.eq!(abi.cu_device_get_count(Mem.addr_of(mut cnt)), cc.CUDA_SUCCESS)
  test.eq!(cnt, 2_i32)
  dev: Int32 = -1_i32
  test.eq!(abi.cu_device_get(Mem.addr_of(mut dev), 1_i32), cc.CUDA_SUCCESS)
  test.eq!(dev, 1_i32)
  test.eq!(abi.cu_device_get(Mem.addr_of(mut dev), 2_i32), cc.CUDA_ERROR_INVALID_VALUE)

  mem_v2: UInt64 = 0_u64
  test.eq!(abi.cu_device_total_mem_v2(Mem.addr_of(mut mem_v2), 0_i32), cc.CUDA_SUCCESS)
  test.eq!(mem_v2, 25769803776_u64)
  mem_v1: UInt32 = 0_u32
  test.eq!(abi.cu_device_total_mem(Mem.addr_of(mut mem_v1), 0_i32), cc.CUDA_SUCCESS)
  test.eq!(mem_v1, 0xFFFFFFFF_u32)

  maj: Int32 = 0_i32
  min: Int32 = 0_i32
  test.eq!(abi.cu_device_compute_capability(Mem.addr_of(mut maj), Mem.addr_of(mut min), 0_i32), cc.CUDA_SUCCESS)
  test.eq!(maj, 8_i32)
  test.eq!(min, 6_i32)
  attr_v: Int32 = 0_i32
  test.eq!(abi.cu_device_get_attribute(Mem.addr_of(mut attr_v), cc.CU_DEVICE_ATTR_MAX_THREADS_PER_BLOCK, 0_i32), cc.CUDA_SUCCESS)
  test.eq!(attr_v, 1024_i32)

  # Context, Memory, Stream, Event lifecycle
  ctx_raw: UInt64 = 0_u64
  test.eq!(abi.cu_ctx_create_v2(Mem.addr_of(mut ctx_raw), 0_u32, 0_i32), cc.CUDA_SUCCESS)
  assert(ctx_raw >= 1_u64)
  api_v: UInt32 = 0_u32
  test.eq!(abi.cu_ctx_get_api_version(Ffi.null, Mem.addr_of(mut api_v)), cc.CUDA_SUCCESS)
  test.eq!(api_v, cc.HELIOS_CUDA_CTX_API_VERSION)
  test.eq!(abi.cu_ctx_synchronize, cc.CUDA_SUCCESS)

  dptr: UInt64 = 0_u64
  test.eq!(abi.cu_mem_alloc_v2(Mem.addr_of(mut dptr), 4096_u64), cc.CUDA_SUCCESS)
  assert(dptr >= 0x0000_7000_0000_0000_u64)
  test.eq!(abi.cu_mem_free_v2(dptr), cc.CUDA_SUCCESS)

  stream_raw: UInt64 = 0_u64
  test.eq!(abi.cu_stream_create(Mem.addr_of(mut stream_raw), 0_u32), cc.CUDA_SUCCESS)
  assert(stream_raw >= 1_u64)
  test.eq!(abi.cu_stream_synchronize(Ffi.null), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_stream_destroy_v2(Mem.addr_of(stream_raw)), cc.CUDA_SUCCESS)

  event_raw: UInt64 = 0_u64
  test.eq!(abi.cu_event_create(Mem.addr_of(mut event_raw), 0_u32), cc.CUDA_SUCCESS)
  assert(event_raw >= 1_u64)
  test.eq!(abi.cu_event_destroy_v2(Mem.addr_of(event_raw)), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_ctx_destroy_v2(Mem.addr_of(ctx_raw)), cc.CUDA_SUCCESS)

  # Dynamic symbol resolution: cuGetProcAddress & cuGetProcAddress_v2
  cs_init = make_cstr("cuInit")
  cs_tot = make_cstr("cuDeviceTotalMem")
  cs_missing = make_cstr("cuDoesNotExist")
  assert(abi.cstr_ptr_eq?(cs_init.as_ptr, "cuInit"))
  assert(!Ffi.null?(abi.resolve_cuda_proc_ptr(cs_init.as_ptr, 12060_i32)))
  test.eq!(abi.resolve_cuda_symbol_id("cuDeviceTotalMem", 12060_i32), 5_u32)
  test.eq!(abi.resolve_cuda_symbol_id("cuDeviceTotalMem", 3010_i32), 6_u32)

  pfn_out: UInt64 = 0_u64
  test.eq!(abi.cu_get_proc_address(cs_tot.as_ptr, Mem.addr_of(mut pfn_out), 12060_i32, 0_u64), cc.CUDA_SUCCESS)
  assert(pfn_out != 0_u64)
  test.eq!(abi.cu_get_proc_address(cs_missing.as_ptr, Mem.addr_of(mut pfn_out), 12060_i32, 0_u64), cc.CUDA_ERROR_NOT_FOUND)

  sym_status: Int32 = -1_i32
  test.eq!(abi.cu_get_proc_address_v2(cs_init.as_ptr, Mem.addr_of(mut pfn_out), 12060_i32, 0_u64, Mem.addr_of(mut sym_status)), cc.CUDA_SUCCESS)
  test.eq!(sym_status, cc.CU_GET_PROC_ADDRESS_SUCCESS)
  test.eq!(abi.cu_get_proc_address_v2(cs_missing.as_ptr, Mem.addr_of(mut pfn_out), 12060_i32, 0_u64, Mem.addr_of(mut sym_status)), cc.CUDA_SUCCESS)
  test.eq!(sym_status, cc.CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND)
end

def main -> Int32
  test_cuda_abi_exports_and_proc_address!
  0_i32
end

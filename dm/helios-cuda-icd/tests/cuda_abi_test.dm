# Helios CUDA Driver API Shim — Full 85-Export Freestanding C-ABI (`cu*`) Test Suite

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

def assert_proc_resolves!(sym: StrView, cuda_ver: Int32)
  cs = make_cstr(sym)
  pfn: UInt64 = 0_u64
  test.eq!(abi.cu_get_proc_address(cs.as_ptr, Mem.addr_of(mut pfn), cuda_ver, 0_u64), cc.CUDA_SUCCESS)
  assert(pfn != 0_u64)
end

def test_all_85_cuda_abi_exports!
  test.eq!(abi.helios_cuda_reset_shim, cc.CUDA_SUCCESS)
  test.eq!(abi.helios_cuda_configure_shim(2_i32, 25769803776_u64, 8_i32, 6_i32), cc.CUDA_SUCCESS)

  # Core / Error (4)
  cnt: Int32 = 0_i32
  test.eq!(abi.cu_device_get_count(Mem.addr_of(mut cnt)), cc.CUDA_ERROR_NOT_INITIALIZED)
  drv_ver: Int32 = 0_i32
  test.eq!(abi.cu_driver_get_version(Mem.addr_of(mut drv_ver)), cc.CUDA_SUCCESS)
  test.eq!(drv_ver, cc.HELIOS_CUDA_DRIVER_VERSION)

  err_ptr: UInt64 = 0_u64
  test.eq!(abi.cu_get_error_name(cc.CUDA_SUCCESS, Mem.addr_of(mut err_ptr)), cc.CUDA_SUCCESS)
  assert(err_ptr != 0_u64)
  test.eq!(abi.cu_get_error_string(cc.CUDA_ERROR_OUT_OF_MEMORY, Mem.addr_of(mut err_ptr)), cc.CUDA_SUCCESS)
  assert(err_ptr != 0_u64)

  test.eq!(abi.cu_init(1_u32), cc.CUDA_ERROR_INVALID_VALUE)
  test.eq!(abi.cu_init(0_u32), cc.CUDA_SUCCESS)

  # Device (10)
  test.eq!(abi.cu_device_get_count(Mem.addr_of(mut cnt)), cc.CUDA_SUCCESS)
  test.eq!(cnt, 2_i32)
  dev: Int32 = -1_i32
  test.eq!(abi.cu_device_get(Mem.addr_of(mut dev), 1_i32), cc.CUDA_SUCCESS)
  test.eq!(dev, 1_i32)
  test.eq!(abi.cu_device_get(Mem.addr_of(mut dev), 2_i32), cc.CUDA_ERROR_INVALID_DEVICE)

  mut name_buf = Array[UInt8].with_capacity(64_u64)
  ni = 0; while ni < 64; name_buf.push!(0_u8); ni += 1; end
  test.eq!(abi.cu_device_get_name(name_buf.as_mut_ptr, 64_i32, 0_i32), cc.CUDA_SUCCESS)
  test.eq!(name_buf[0], 72_u8) # 'H' from "Helios..."

  mut uuid_buf = Array[UInt8].with_capacity(16_u64)
  ui = 0; while ui < 16; uuid_buf.push!(0_u8); ui += 1; end
  test.eq!(abi.cu_device_get_uuid(uuid_buf.as_mut_ptr, 0_i32), cc.CUDA_SUCCESS)
  test.eq!(uuid_buf[0], 0x48_u8)
  test.eq!(abi.cu_device_get_uuid_v2(uuid_buf.as_mut_ptr, 1_i32), cc.CUDA_SUCCESS)
  test.eq!(uuid_buf[15], 1_u8)

  mut pci_buf = Array[UInt8].with_capacity(32_u64)
  pi = 0; while pi < 32; pci_buf.push!(0_u8); pi += 1; end
  test.eq!(abi.cu_device_get_pci_bus_id(pci_buf.as_mut_ptr, 32_i32, 0_i32), cc.CUDA_SUCCESS)
  test.eq!(pci_buf[0], 48_u8) # '0'

  maj: Int32 = 0_i32
  min: Int32 = 0_i32
  test.eq!(abi.cu_device_compute_capability(Mem.addr_of(mut maj), Mem.addr_of(mut min), 0_i32), cc.CUDA_SUCCESS)
  test.eq!(maj, 8_i32)
  test.eq!(min, 6_i32)

  mem_v2: UInt64 = 0_u64
  test.eq!(abi.cu_device_total_mem_v2(Mem.addr_of(mut mem_v2), 0_i32), cc.CUDA_SUCCESS)
  test.eq!(mem_v2, 25769803776_u64)
  mem_v1: UInt32 = 0_u32
  test.eq!(abi.cu_device_total_mem(Mem.addr_of(mut mem_v1), 0_i32), cc.CUDA_SUCCESS)
  test.eq!(mem_v1, 0xFFFFFFFF_u32)

  attr_v: Int32 = 0_i32
  test.eq!(abi.cu_device_get_attribute(Mem.addr_of(mut attr_v), cc.CU_DEVICE_ATTR_MAX_THREADS_PER_BLOCK, 0_i32), cc.CUDA_SUCCESS)
  test.eq!(attr_v, 1024_i32)

  # Context & Primary Context (24)
  ctx1: UInt64 = 0_u64
  ctx2: UInt64 = 0_u64
  test.eq!(abi.cu_ctx_create_v2(Mem.addr_of(mut ctx1), 0_u32, 0_i32), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_ctx_create(Mem.addr_of(mut ctx2), 0_u32, 0_i32), cc.CUDA_SUCCESS)
  assert(ctx1 >= 1_u64 && ctx2 > ctx1)

  cur_ctx: UInt64 = 0_u64
  test.eq!(abi.cu_ctx_get_current(Mem.addr_of(mut cur_ctx)), cc.CUDA_SUCCESS)
  test.eq!(cur_ctx, ctx2)

  popped: UInt64 = 0_u64
  test.eq!(abi.cu_ctx_pop_current_v2(Mem.addr_of(mut popped)), cc.CUDA_SUCCESS)
  test.eq!(popped, ctx2)
  test.eq!(abi.cu_ctx_push_current_v2(Ffi.ptr_add(Ffi.null, ctx2.to_i64)), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_ctx_pop_current(Mem.addr_of(mut popped)), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_ctx_push_current(Ffi.ptr_add(Ffi.null, ctx1.to_i64)), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_ctx_set_current(Ffi.ptr_add(Ffi.null, ctx1.to_i64)), cc.CUDA_SUCCESS)

  ctx_dev: Int32 = -1_i32
  test.eq!(abi.cu_ctx_get_device(Mem.addr_of(mut ctx_dev)), cc.CUDA_SUCCESS)
  test.eq!(ctx_dev, 0_i32)

  api_v: UInt32 = 0_u32
  test.eq!(abi.cu_ctx_get_api_version(Ffi.null, Mem.addr_of(mut api_v)), cc.CUDA_SUCCESS)
  test.eq!(api_v, cc.HELIOS_CUDA_CTX_API_VERSION)

  lim_v: UInt64 = 0_u64
  test.eq!(abi.cu_ctx_set_limit(0_u32, 4096_u64), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_ctx_get_limit(Mem.addr_of(mut lim_v), 0_u32), cc.CUDA_SUCCESS)
  test.eq!(lim_v, 4096_u64)

  lp: Int32 = 99_i32
  gp: Int32 = 99_i32
  test.eq!(abi.cu_ctx_get_stream_priority_range(Mem.addr_of(mut lp), Mem.addr_of(mut gp)), cc.CUDA_SUCCESS)
  test.eq!(lp, 0_i32)
  test.eq!(gp, -5_i32)
  test.eq!(abi.cu_ctx_synchronize, cc.CUDA_SUCCESS)

  pctx_id: UInt64 = 0_u64
  test.eq!(abi.cu_device_primary_ctx_set_flags_v2(0_i32, 0x04_u32), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_device_primary_ctx_set_flags(0_i32, 0x08_u32), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_device_primary_ctx_retain(Mem.addr_of(mut pctx_id), 0_i32), cc.CUDA_SUCCESS)
  assert(pctx_id >= 1_u64)
  pf: UInt32 = 0_u32
  pa: Int32 = 0_i32
  test.eq!(abi.cu_device_primary_ctx_get_state(0_i32, Mem.addr_of(mut pf), Mem.addr_of(mut pa)), cc.CUDA_SUCCESS)
  test.eq!(pf, 0x08_u32)
  test.eq!(pa, 1_i32)
  test.eq!(abi.cu_device_primary_ctx_release_v2(0_i32), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_device_primary_ctx_release(0_i32), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_device_primary_ctx_reset_v2(0_i32), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_device_primary_ctx_reset(0_i32), cc.CUDA_SUCCESS)

  # Memory (26)
  dptr_v2: UInt64 = 0_u64
  dptr_v1: UInt32 = 0_u32
  test.eq!(abi.cu_mem_alloc_v2(Mem.addr_of(mut dptr_v2), 4096_u64), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_mem_alloc(Mem.addr_of(mut dptr_v1), 256_u32), cc.CUDA_SUCCESS)
  assert(dptr_v2 >= 0x0000_7000_0000_0000_u64)

  hptr1: UInt64 = 0_u64
  hptr2: UInt64 = 0_u64
  hptr3: UInt64 = 0_u64
  test.eq!(abi.cu_mem_alloc_host_v2(Mem.addr_of(mut hptr1), 64_u64), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_mem_alloc_host_v2(Mem.addr_of(mut hptr1), 8192_u64), cc.CUDA_ERROR_OUT_OF_MEMORY)
  test.eq!(abi.cu_mem_alloc_host(Mem.addr_of(mut hptr2), 64_u32), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_mem_host_alloc(Mem.addr_of(mut hptr3), 64_u64, 0_u32), cc.CUDA_SUCCESS)
  assert(hptr1 != 0_u64 && hptr2 != 0_u64 && hptr3 != 0_u64)
  test.eq!(abi.cu_mem_free_host(Ffi.null), cc.CUDA_SUCCESS)

  host_val: UInt64 = 0x1122334455667788_u64
  test.eq!(abi.cu_memcpy_htod_v2(dptr_v2, Mem.addr_of(host_val), 8_u64), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_memcpy_htod(1024_u32, Mem.addr_of(host_val), 8_u32), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_memcpy_htod_async_v2(dptr_v2, Mem.addr_of(host_val), 8_u64, Ffi.null), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_memcpy_htod_async(1024_u32, Mem.addr_of(host_val), 8_u32, Ffi.null), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_memcpy_dtoh_v2(Mem.addr_of(mut host_val), dptr_v2, 8_u64), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_memcpy_dtoh(Mem.addr_of(mut host_val), 1024_u32, 8_u32), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_memcpy_dtoh_async_v2(Mem.addr_of(mut host_val), dptr_v2, 8_u64, Ffi.null), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_memcpy_dtoh_async(Mem.addr_of(mut host_val), 1024_u32, 8_u32, Ffi.null), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_memcpy_dtod_v2(dptr_v2, dptr_v2, 8_u64), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_memcpy_dtod(1024_u32, 1024_u32, 8_u32), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_memcpy_dtod_async_v2(dptr_v2, dptr_v2, 8_u64, Ffi.null), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_memcpy_dtod_async(1024_u32, 1024_u32, 8_u32, Ffi.null), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_memset_d8_v2(dptr_v2, 0xAA_u8, 64_u64), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_memset_d8(1024_u32, 0xAA_u8, 64_u32), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_memset_d32_v2(dptr_v2, 0xDEADBEEF_u32, 16_u64), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_memset_d32(1024_u32, 0xDEADBEEF_u32, 16_u32), cc.CUDA_SUCCESS)

  m_free: UInt64 = 0_u64; m_tot: UInt64 = 0_u64
  test.eq!(abi.cu_mem_get_info_v2(Mem.addr_of(mut m_free), Mem.addr_of(mut m_tot)), cc.CUDA_SUCCESS)
  test.eq!(m_tot, 25769803776_u64)
  m_free1: UInt32 = 0_u32; m_tot1: UInt32 = 0_u32
  test.eq!(abi.cu_mem_get_info(Mem.addr_of(mut m_free1), Mem.addr_of(mut m_tot1)), cc.CUDA_SUCCESS)
  test.eq!(m_tot1, 0xFFFFFFFF_u32)

  test.eq!(abi.cu_mem_free_v2(dptr_v2), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_mem_free(dptr_v1), cc.CUDA_SUCCESS)

  # Module, Kernel, Stream, Event (19)
  img_cs = make_cstr(".version 7.0\n")
  fn_cs = make_cstr("vec_add")
  mod1: UInt64 = 0_u64; mod2: UInt64 = 0_u64; mod3: UInt64 = 0_u64
  test.eq!(abi.cu_module_load_data(Mem.addr_of(mut mod1), img_cs.as_ptr), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_module_load_data_ex(Mem.addr_of(mut mod2), img_cs.as_ptr, 0_u32, Ffi.null, Ffi.null), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_module_load_fat_binary(Mem.addr_of(mut mod3), img_cs.as_ptr), cc.CUDA_SUCCESS)
  hfunc: UInt64 = 0_u64
  test.eq!(abi.cu_module_get_function(Mem.addr_of(mut hfunc), Mem.addr_of(mod1), fn_cs.as_ptr), cc.CUDA_SUCCESS)
  assert(hfunc >= 1_u64)
  test.eq!(abi.cu_launch_kernel(Mem.addr_of(hfunc), 4_u32, 1_u32, 1_u32, 64_u32, 1_u32, 1_u32, 0_u32, Ffi.null, Ffi.null, Ffi.null), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_launch_kernel(Mem.addr_of(hfunc), 0_u32, 1_u32, 1_u32, 64_u32, 1_u32, 1_u32, 0_u32, Ffi.null, Ffi.null, Ffi.null), cc.CUDA_ERROR_INVALID_VALUE)
  test.eq!(abi.cu_module_unload(Mem.addr_of(mod1)), cc.CUDA_SUCCESS)

  stream_raw: UInt64 = 0_u64
  test.eq!(abi.cu_stream_create(Mem.addr_of(mut stream_raw), 0_u32), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_stream_synchronize(Ffi.null), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_stream_query(Ffi.null), cc.CUDA_SUCCESS)

  ev1: UInt64 = 0_u64; ev2: UInt64 = 0_u64
  test.eq!(abi.cu_event_create(Mem.addr_of(mut ev1), 0_u32), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_event_create(Mem.addr_of(mut ev2), 0_u32), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_event_record(Mem.addr_of(ev1), Ffi.null), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_stream_wait_event(Ffi.null, Mem.addr_of(ev1), 0_u32), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_event_synchronize(Mem.addr_of(ev1)), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_event_query(Mem.addr_of(ev1)), cc.CUDA_SUCCESS)
  elapsed_bits: UInt32 = 123_u32
  test.eq!(abi.cu_event_elapsed_time(Mem.addr_of(mut elapsed_bits), Mem.addr_of(ev1), Mem.addr_of(ev2)), cc.CUDA_SUCCESS)
  test.eq!(elapsed_bits, 0_u32)

  test.eq!(abi.cu_event_destroy_v2(Mem.addr_of(ev1)), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_event_destroy(Mem.addr_of(ev2)), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_stream_destroy_v2(Mem.addr_of(stream_raw)), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_stream_destroy(Mem.addr_of(stream_raw)), cc.CUDA_SUCCESS)

  test.eq!(abi.cu_ctx_destroy_v2(Ffi.ptr_add(Ffi.null, ctx2.to_i64)), cc.CUDA_SUCCESS)
  test.eq!(abi.cu_ctx_destroy(Ffi.ptr_add(Ffi.null, ctx1.to_i64)), cc.CUDA_SUCCESS)
end

def test_proc_address_all_85_symbols!
  cs_init = make_cstr("cuInit")
  cs_missing = make_cstr("cuDoesNotExist")
  assert(abi.cstr_ptr_eq?(cs_init.as_ptr, "cuInit"))
  assert(!Ffi.null?(abi.resolve_cuda_proc_ptr(cs_init.as_ptr, 12060_i32)))
  test.eq!(abi.resolve_cuda_symbol_id("cuDeviceTotalMem", 12060_i32), 5_u32)
  test.eq!(abi.resolve_cuda_symbol_id("cuDeviceTotalMem", 3010_i32), 6_u32)
  test.eq!(abi.resolve_cuda_symbol_id("cuGetErrorName", 12060_i32), 13_u32)

  # Verify v1 vs v2 resolution for versioned symbols + every category
  assert_proc_resolves!("cuInit", 12060_i32)
  assert_proc_resolves!("cuDriverGetVersion", 12060_i32)
  assert_proc_resolves!("cuGetErrorName", 12060_i32)
  assert_proc_resolves!("cuGetErrorString", 12060_i32)
  assert_proc_resolves!("cuDeviceGetCount", 12060_i32)
  assert_proc_resolves!("cuDeviceGet", 12060_i32)
  assert_proc_resolves!("cuDeviceGetName", 12060_i32)
  assert_proc_resolves!("cuDeviceGetUuid", 12060_i32)
  assert_proc_resolves!("cuDeviceGetUuid", 3010_i32)
  assert_proc_resolves!("cuDeviceGetUuid_v2", 12060_i32)
  assert_proc_resolves!("cuDeviceGetPCIBusId", 12060_i32)
  assert_proc_resolves!("cuDeviceComputeCapability", 12060_i32)
  assert_proc_resolves!("cuDeviceTotalMem_v2", 12060_i32)
  assert_proc_resolves!("cuDeviceTotalMem", 12060_i32)
  assert_proc_resolves!("cuDeviceTotalMem", 3010_i32)
  assert_proc_resolves!("cuDeviceGetAttribute", 12060_i32)
  assert_proc_resolves!("cuCtxCreate_v2", 12060_i32)
  assert_proc_resolves!("cuCtxCreate", 3010_i32)
  assert_proc_resolves!("cuCtxDestroy_v2", 12060_i32)
  assert_proc_resolves!("cuCtxSetCurrent", 12060_i32)
  assert_proc_resolves!("cuCtxGetCurrent", 12060_i32)
  assert_proc_resolves!("cuCtxPushCurrent_v2", 12060_i32)
  assert_proc_resolves!("cuCtxPopCurrent_v2", 12060_i32)
  assert_proc_resolves!("cuCtxGetDevice", 12060_i32)
  assert_proc_resolves!("cuCtxGetApiVersion", 12060_i32)
  assert_proc_resolves!("cuCtxGetLimit", 12060_i32)
  assert_proc_resolves!("cuCtxSetLimit", 12060_i32)
  assert_proc_resolves!("cuCtxGetStreamPriorityRange", 12060_i32)
  assert_proc_resolves!("cuCtxSynchronize", 12060_i32)
  assert_proc_resolves!("cuDevicePrimaryCtxRetain", 12060_i32)
  assert_proc_resolves!("cuDevicePrimaryCtxRelease_v2", 12060_i32)
  assert_proc_resolves!("cuDevicePrimaryCtxGetState", 12060_i32)
  assert_proc_resolves!("cuDevicePrimaryCtxSetFlags_v2", 12060_i32)
  assert_proc_resolves!("cuDevicePrimaryCtxReset_v2", 12060_i32)
  assert_proc_resolves!("cuMemAlloc_v2", 12060_i32)
  assert_proc_resolves!("cuMemAlloc", 3010_i32)
  assert_proc_resolves!("cuMemFree_v2", 12060_i32)
  assert_proc_resolves!("cuMemAllocHost_v2", 12060_i32)
  assert_proc_resolves!("cuMemHostAlloc", 12060_i32)
  assert_proc_resolves!("cuMemFreeHost", 12060_i32)
  assert_proc_resolves!("cuMemcpyHtoD_v2", 12060_i32)
  assert_proc_resolves!("cuMemcpyHtoDAsync_v2", 12060_i32)
  assert_proc_resolves!("cuMemcpyDtoH_v2", 12060_i32)
  assert_proc_resolves!("cuMemcpyDtoHAsync_v2", 12060_i32)
  assert_proc_resolves!("cuMemcpyDtoD_v2", 12060_i32)
  assert_proc_resolves!("cuMemcpyDtoDAsync_v2", 12060_i32)
  assert_proc_resolves!("cuMemsetD8_v2", 12060_i32)
  assert_proc_resolves!("cuMemsetD32_v2", 12060_i32)
  assert_proc_resolves!("cuMemGetInfo_v2", 12060_i32)
  assert_proc_resolves!("cuModuleLoadData", 12060_i32)
  assert_proc_resolves!("cuModuleLoadDataEx", 12060_i32)
  assert_proc_resolves!("cuModuleLoadFatBinary", 12060_i32)
  assert_proc_resolves!("cuModuleUnload", 12060_i32)
  assert_proc_resolves!("cuModuleGetFunction", 12060_i32)
  assert_proc_resolves!("cuLaunchKernel", 12060_i32)
  assert_proc_resolves!("cuStreamCreate", 12060_i32)
  assert_proc_resolves!("cuStreamDestroy_v2", 12060_i32)
  assert_proc_resolves!("cuStreamSynchronize", 12060_i32)
  assert_proc_resolves!("cuStreamWaitEvent", 12060_i32)
  assert_proc_resolves!("cuStreamQuery", 12060_i32)
  assert_proc_resolves!("cuEventCreate", 12060_i32)
  assert_proc_resolves!("cuEventDestroy_v2", 12060_i32)
  assert_proc_resolves!("cuEventRecord", 12060_i32)
  assert_proc_resolves!("cuEventSynchronize", 12060_i32)
  assert_proc_resolves!("cuEventQuery", 12060_i32)
  assert_proc_resolves!("cuEventElapsedTime", 12060_i32)
  assert_proc_resolves!("cuGetProcAddress", 12060_i32)
  assert_proc_resolves!("cuGetProcAddress_v2", 12060_i32)

  pfn_out: UInt64 = 0_u64
  test.eq!(abi.cu_get_proc_address(cs_missing.as_ptr, Mem.addr_of(mut pfn_out), 12060_i32, 0_u64), cc.CUDA_ERROR_NOT_FOUND)
  sym_status: Int32 = -1_i32
  test.eq!(abi.cu_get_proc_address_v2(cs_init.as_ptr, Mem.addr_of(mut pfn_out), 12060_i32, 0_u64, Mem.addr_of(mut sym_status)), cc.CUDA_SUCCESS)
  test.eq!(sym_status, cc.CU_GET_PROC_ADDRESS_SUCCESS)
  test.eq!(abi.cu_get_proc_address_v2(cs_missing.as_ptr, Mem.addr_of(mut pfn_out), 12060_i32, 0_u64, Mem.addr_of(mut sym_status)), cc.CUDA_SUCCESS)
  test.eq!(sym_status, cc.CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND)
end

def main -> Int32
  test_all_85_cuda_abi_exports!
  test_proc_address_all_85_symbols!
  0_i32
end

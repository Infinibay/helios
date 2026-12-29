# Unit & C-ABI Tests for `src/cdylib_cuda.dm` (Live CUDA Driver API Shared Library)
#
# Kept in its own test binary (separate from `cuda_abi.dm`) so its 85 `#[export("cu*")]`
# C-ABI symbols never collide with the freestanding `no_alloc` `cuda_abi.dm` exports.

module CdylibCudaTest

import std.test as test
import std.os as os
import src.cuda_core as cc
import src.rpc_transport as tr
import src.cdylib_cuda as ccu

def cstr_buf(s: StrView) -> Array[UInt8]
  mut a = Array[UInt8].with_capacity((s.size + 1).to_size)
  for i in 0...s.size
    a.push!(s.byte_at(i))
  end
  a.push!(0_u8)
  a
end

def test_all_86_cdylib_cuda_pub_defs!
  # Deterministic unreachable TCP port so offline validation paths run cleanly without touching :9456
  os.set_env!("HELIOS_TRANSPORT", "tcp")
  os.set_env!("HELIOS_HOST_ADDR", "127.0.0.1:1")

  # 1. Init, driver version, error strings
  test.eq!(ccu.live_cu_init(1_u32), cc.CUDA_ERROR_INVALID_VALUE)
  test.eq!(ccu.live_cu_init(0_u32), cc.CUDA_ERROR_NO_DEVICE)
  mut ver: Int32 = 0_i32
  test.eq!(ccu.live_cu_driver_get_version(Mem.addr_of(ver)), cc.CUDA_SUCCESS)
  test.eq!(ver, cc.HELIOS_CUDA_DRIVER_VERSION)
  mut err_p: RawPtr = Ffi.null
  test.eq!(ccu.live_cu_get_error_name(0_u32, Mem.addr_of(err_p)), cc.CUDA_SUCCESS)
  test.eq!(Ffi.null?(err_p), false)
  test.eq!(ccu.live_cu_get_error_string(1_u32, Mem.addr_of(err_p)), cc.CUDA_SUCCESS)
  test.eq!(Ffi.null?(err_p), false)

  # 2. Device queries (offline / null safety)
  mut cnt: Int32 = 0_i32
  _ = ccu.live_cu_device_get_count(Mem.addr_of(cnt))
  mut dev: Int32 = -1_i32
  _ = ccu.live_cu_device_get(Mem.addr_of(dev), 0_i32)
  mut name_buf = Array[UInt8].filled(64, 0_u8)
  _ = ccu.live_cu_device_get_name(name_buf.as_ptr, 64_i32, 0_i32)
  mut uuid_buf = Array[UInt8].filled(16, 0_u8)
  _ = ccu.live_cu_device_get_uuid(uuid_buf.as_ptr, 0_i32)
  _ = ccu.live_cu_device_get_uuid_v2(uuid_buf.as_ptr, 0_i32)
  mut pci_buf = Array[UInt8].filled(32, 0_u8)
  _ = ccu.live_cu_device_get_pci_bus_id(pci_buf.as_ptr, 32_i32, 0_i32)
  mut attr_val: Int32 = 0_i32
  _ = ccu.live_cu_device_get_attribute(Mem.addr_of(attr_val), 75_i32, 0_i32)
  mut maj: Int32 = 0_i32
  mut min: Int32 = 0_i32
  _ = ccu.live_cu_device_compute_capability(Mem.addr_of(maj), Mem.addr_of(min), 0_i32)
  mut total_mem: UInt64 = 0_u64
  _ = ccu.live_cu_device_total_mem_v2(Mem.addr_of(total_mem), 0_i32)
  _ = ccu.live_cu_device_total_mem(Mem.addr_of(total_mem), 0_i32)

  # 3. Contexts, stack, limits, priority range, sync, primary ctx (all validate NOT_INITIALIZED when offline)
  mut ctx: RawPtr = Ffi.null
  _ = ccu.live_cu_ctx_create_v2(Mem.addr_of(ctx), 0_u32, 0_i32)
  _ = ccu.live_cu_ctx_create(Mem.addr_of(ctx), 0_u32, 0_i32)
  _ = ccu.live_cu_ctx_set_current(Ffi.null)
  _ = ccu.live_cu_ctx_get_current(Mem.addr_of(ctx))
  _ = ccu.live_cu_ctx_push_current_v2(Ffi.null)
  _ = ccu.live_cu_ctx_push_current(Ffi.null)
  _ = ccu.live_cu_ctx_pop_current_v2(Mem.addr_of(ctx))
  _ = ccu.live_cu_ctx_pop_current(Mem.addr_of(ctx))
  _ = ccu.live_cu_ctx_get_device(Mem.addr_of(dev))
  mut api_v: UInt32 = 0_u32
  test.eq!(ccu.live_cu_ctx_get_api_version(Ffi.null, Mem.addr_of(api_v)), cc.CUDA_ERROR_NOT_INITIALIZED)
  mut lim_v: UInt64 = 0_u64
  _ = ccu.live_cu_ctx_get_limit(Mem.addr_of(lim_v), 0_u32)
  _ = ccu.live_cu_ctx_set_limit(0_u32, 1024_u64)
  mut least: Int32 = 0_i32
  mut greatest: Int32 = 0_i32
  _ = ccu.live_cu_ctx_get_stream_priority_range(Mem.addr_of(least), Mem.addr_of(greatest))
  _ = ccu.live_cu_ctx_synchronize
  _ = ccu.live_cu_ctx_destroy_v2(Ffi.null)
  _ = ccu.live_cu_ctx_destroy(Ffi.null)

  _ = ccu.live_cu_device_primary_ctx_retain(Mem.addr_of(ctx), 0_i32)
  _ = ccu.live_cu_device_primary_ctx_release_v2(0_i32)
  _ = ccu.live_cu_device_primary_ctx_release(0_i32)
  mut pflags: UInt32 = 0_u32
  mut pactive: Int32 = 0_i32
  test.eq!(ccu.live_cu_device_primary_ctx_get_state(0_i32, Mem.addr_of(pflags), Mem.addr_of(pactive)), cc.CUDA_ERROR_NOT_INITIALIZED)
  test.eq!(ccu.live_cu_device_primary_ctx_set_flags_v2(0_i32, 1_u32), cc.CUDA_ERROR_NOT_INITIALIZED)
  test.eq!(ccu.live_cu_device_primary_ctx_set_flags(0_i32, 2_u32), cc.CUDA_ERROR_NOT_INITIALIZED)
  test.eq!(ccu.live_cu_device_primary_ctx_reset_v2(0_i32), cc.CUDA_ERROR_NOT_INITIALIZED)
  test.eq!(ccu.live_cu_device_primary_ctx_reset(0_i32), cc.CUDA_ERROR_NOT_INITIALIZED)

  # 4. Memory (device + host pinned `CAllocBuf` roundtrip + memcpy + memset)
  mut mfree: UInt64 = 0_u64
  mut mtot: UInt64 = 0_u64
  _ = ccu.live_cu_mem_get_info_v2(Mem.addr_of(mfree), Mem.addr_of(mtot))
  _ = ccu.live_cu_mem_get_info(Mem.addr_of(mfree), Mem.addr_of(mtot))
  mut dptr: UInt64 = 0_u64
  _ = ccu.live_cu_mem_alloc_v2(Mem.addr_of(dptr), 256_u64)
  _ = ccu.live_cu_mem_alloc(Mem.addr_of(dptr), 256_u64)
  _ = ccu.live_cu_mem_free_v2(0_u64)
  _ = ccu.live_cu_mem_free(0_u64)

  mut hptr1: RawPtr = Ffi.null
  mut hptr2: RawPtr = Ffi.null
  mut hptr3: RawPtr = Ffi.null
  test.eq!(ccu.live_cu_mem_alloc_host_v2(Mem.addr_of(hptr1), 64_u64), cc.CUDA_SUCCESS)
  test.eq!(Ffi.null?(hptr1), false)
  test.eq!(ccu.live_cu_mem_alloc_host(Mem.addr_of(hptr2), 64_u64), cc.CUDA_SUCCESS)
  test.eq!(ccu.live_cu_mem_host_alloc(Mem.addr_of(hptr3), 64_u64, 0_u32), cc.CUDA_SUCCESS)
  test.eq!(ccu.live_cu_mem_free_host(hptr1), cc.CUDA_SUCCESS)
  test.eq!(ccu.live_cu_mem_free_host(hptr2), cc.CUDA_SUCCESS)
  test.eq!(ccu.live_cu_mem_free_host(hptr3), cc.CUDA_SUCCESS)

  mut host_buf = Array[UInt8].filled(16, 0_u8)
  _ = ccu.live_cu_memcpy_htod_v2(1_u64, host_buf.as_ptr, 0_u64)
  _ = ccu.live_cu_memcpy_htod(1_u64, host_buf.as_ptr, 0_u64)
  _ = ccu.live_cu_memcpy_htod_async_v2(1_u64, host_buf.as_ptr, 0_u64, Ffi.null)
  _ = ccu.live_cu_memcpy_htod_async(1_u64, host_buf.as_ptr, 0_u64, Ffi.null)
  _ = ccu.live_cu_memcpy_dtoh_v2(host_buf.as_ptr, 1_u64, 0_u64)
  _ = ccu.live_cu_memcpy_dtoh(host_buf.as_ptr, 1_u64, 0_u64)
  _ = ccu.live_cu_memcpy_dtoh_async_v2(host_buf.as_ptr, 1_u64, 0_u64, Ffi.null)
  _ = ccu.live_cu_memcpy_dtoh_async(host_buf.as_ptr, 1_u64, 0_u64, Ffi.null)
  _ = ccu.live_cu_memcpy_dtod_v2(1_u64, 2_u64, 0_u64)
  _ = ccu.live_cu_memcpy_dtod(1_u64, 2_u64, 0_u64)
  _ = ccu.live_cu_memcpy_dtod_async_v2(1_u64, 2_u64, 0_u64, Ffi.null)
  _ = ccu.live_cu_memcpy_dtod_async(1_u64, 2_u64, 0_u64, Ffi.null)
  _ = ccu.live_cu_memset_d8_v2(1_u64, 0xAA_u8, 16_u64)
  _ = ccu.live_cu_memset_d8(1_u64, 0xAA_u8, 16_u64)
  _ = ccu.live_cu_memset_d32_v2(1_u64, 0xCAFEBABE_u32, 4_u64)
  _ = ccu.live_cu_memset_d32(1_u64, 0xCAFEBABE_u32, 4_u64)

  # 5. Modules, functions, kernel launch
  mut mod_h: RawPtr = Ffi.null
  mut fn_h: RawPtr = Ffi.null
  ptx = cstr_buf(".version 7.0\n")
  kname = cstr_buf("write_magic")
  _ = ccu.live_cu_module_load_data(Mem.addr_of(mod_h), ptx.as_ptr)
  _ = ccu.live_cu_module_load_data_ex(Mem.addr_of(mod_h), ptx.as_ptr, 0_u32, Ffi.null, Ffi.null)
  _ = ccu.live_cu_module_load_fat_binary(Mem.addr_of(mod_h), ptx.as_ptr)
  _ = ccu.live_cu_module_get_function(Mem.addr_of(fn_h), mod_h, kname.as_ptr)
  _ = ccu.live_cu_launch_kernel(fn_h, 1_u32, 1_u32, 1_u32, 1_u32, 1_u32, 1_u32, 0_u32, Ffi.null, Ffi.null, Ffi.null)
  _ = ccu.live_cu_module_unload(mod_h)

  # 6. Streams & Events
  mut st_h: RawPtr = Ffi.null
  mut ev_h: RawPtr = Ffi.null
  _ = ccu.live_cu_stream_create(Mem.addr_of(st_h), 0_u32)
  _ = ccu.live_cu_stream_synchronize(st_h)
  _ = ccu.live_cu_stream_wait_event(st_h, ev_h, 0_u32)
  _ = ccu.live_cu_stream_query(st_h)
  _ = ccu.live_cu_stream_destroy_v2(st_h)
  _ = ccu.live_cu_stream_destroy(st_h)

  _ = ccu.live_cu_event_create(Mem.addr_of(ev_h), 0_u32)
  _ = ccu.live_cu_event_record(ev_h, st_h)
  _ = ccu.live_cu_event_synchronize(ev_h)
  _ = ccu.live_cu_event_query(ev_h)
  mut ms: Float32 = 0.0_f32
  _ = ccu.live_cu_event_elapsed_time(Mem.addr_of(ms), ev_h, ev_h)
  _ = ccu.live_cu_event_destroy_v2(ev_h)
  _ = ccu.live_cu_event_destroy(ev_h)

  # 7. cuGetProcAddress & cuGetProcAddress_v2
  mut fn_ptr: RawPtr = Ffi.null
  mut pstat: UInt32 = 0_u32
  sym_init = cstr_buf("cuInit")
  test.eq!(ccu.live_cu_get_proc_address(sym_init.as_ptr, Mem.addr_of(fn_ptr), 12040_i32, 0_u64), cc.CUDA_SUCCESS)
  test.eq!(Ffi.null?(fn_ptr), false)
  test.eq!(ccu.live_cu_get_proc_address_v2(sym_init.as_ptr, Mem.addr_of(fn_ptr), 12040_i32, 0_u64, Mem.addr_of(pstat)), cc.CUDA_SUCCESS)
  test.eq!(pstat, 0_u32)
  sym_missing = cstr_buf("cuNotARealSymbolXYZ")
  test.eq!(ccu.live_cu_get_proc_address(sym_missing.as_ptr, Mem.addr_of(fn_ptr), 12040_i32, 0_u64), cc.CUDA_ERROR_NOT_FOUND)

  # 8. Shutdown & CudaTransportClient raw fd roundtrip
  ccu.live_cuda_shutdown!
  mut raw_c = tr.CudaTransportClient.from_raw_tcp_fd(55_i32, 9_u64, 5_u64)
  test.eq!(raw_c.next_seq_id, 9_u64)
  test.eq!(raw_c.active_features, 5_u64)
  test.eq!(raw_c.into_raw_tcp_fd!, 55_i32)
end

def main -> Int32
  test_all_86_cdylib_cuda_pub_defs!
  0_i32
end

# Unit & Live SHM-Broker (`SCM_RIGHTS` + BulkArena) E2E Tests for `src/cdylib_cuda.dm`
#
# Kept in its own test binary (separate from `cuda_abi.dm`) so its 85 `#[export("cu*")]`
# C-ABI symbols never collide with the freestanding `no_alloc` `cuda_abi.dm` exports.

module CdylibCudaTest

import std.test as test
import std.os as os
import std.os.ffi as ffi
import std.os.time as ostime
import std.io.fs as fs
import std.net as net
import std.sync.thread as sthread
import helios_shm.constants as shm_c
import helios_shm.geometry as shm_geom
import helios_shm.region as shm_reg
import helios_proto.opcodes as op
import helios_proto.codec as pcodec
import helios_guest_agent.unix_server as ga_unix
import src.cuda_core as cc
import src.cuda_struct_offsets as cso
import src.rpc_codec as rcodec
import src.rpc_transport as tr
import src.cdylib_cuda as ccu

const MIB: UInt64 = 1048576_u64

def cstr_buf(s: StrView) -> Array[UInt8]
  mut a = Array[UInt8].with_capacity((s.size + 1).to_size)
  for i in 0...s.size
    a.push!(s.byte_at(i))
  end
  a.push!(0_u8)
  a
end

def mock_cuda_resp(opcode: UInt16) -> Array[UInt8]
  if opcode == op.OP_CUDA_DEVICE_GET_COUNT
    rcodec.encode_resp_i32(cc.CUDA_SUCCESS, 2_i32)
  elsif opcode == op.OP_CUDA_DEVICE_GET_NAME
    rcodec.encode_resp_name(cc.CUDA_SUCCESS, "Helios SHM CUDA A5000")
  elsif opcode == op.OP_CUDA_CTX_CREATE
    rcodec.encode_resp_u64(cc.CUDA_SUCCESS, 0x5501_u64)
  elsif opcode == op.OP_CUDA_MEM_ALLOC
    rcodec.encode_resp_u64(cc.CUDA_SUCCESS, 0x70001000_u64)
  elsif opcode == op.OP_CUDA_MEMCPY_DTOH
    mut large = Array[UInt8].filled(24576, 0xEF_u8)
    rcodec.encode_resp_data(cc.CUDA_SUCCESS, large.as_bytes)
  elsif opcode == op.OP_CUDA_FUNC_GET_PARAM_INFO
    mut offs = Array[UInt32].with_capacity(1_u64)
    offs.push!(0_u32)
    mut szs = Array[UInt32].with_capacity(1_u64)
    szs.push!(8_u32)
    rcodec.encode_resp_param_info(cc.CUDA_SUCCESS, offs, szs)
  else
    rcodec.encode_resp_status(cc.CUDA_SUCCESS)
  end
end

def test_all_86_cdylib_cuda_pub_defs!
  # Deterministic unreachable TCP port so offline validation paths run cleanly without touching :9456
  os.set_env!("HELIOS_TRANSPORT", "tcp")
  os.set_env!("HELIOS_HOST_ADDR", "127.0.0.1:1")
  assert(tr.resolve_cuda_broker_socket_from_env.none?)
  assert(tr.connect_raw_shm_from_env.err?)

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

def test_cdylib_cuda_live_shm_broker_and_bulk_arena!
  region = shm_reg.ShmRegion.create_memfd("helios-cuda-cdylib-shm-e2e", 4_u64 * MIB) or do assert(false); return end
  host_reg = region.clone_region
  cfg = shm_geom.ShmLayoutConfig.compact_for_testing(1_u32)
  mut host_sess = shm_reg.ShmHostSession.init(take host_reg, cfg) or do assert(false); return end
  mut host_ch = host_sess.take_queue_channel!(0_u32) or do assert(false); return end

  init_reg = region.clone_region
  task_scope do |hs_scope|
    gt = hs_scope.spawn(take init_reg) do |take ir|
      _gs = shm_reg.ShmGuestSession.attach(
        take ir,
        shm_c.FEAT_COHERENT_SHM | shm_c.FEAT_BULK_ARENA | shm_c.FEAT_MULTI_QUEUE,
        1_u32,
        5000000000_u64
      ) or do assert(false); return end
    end
    _w = host_sess.wait_guest_handshake(5000000000_u64) or do assert(false); return end
    gt.join
  end

  pid = os.pid
  sock_path = "/tmp/helios-cuda-cdylib-shm-#{pid}.sock"
  _rm1 = fs.remove_file(sock_path)
  stop_flag: Int32 = 0_i32
  stop_addr = ffi.ptr_to_u64(Mem.addr_of(mut stop_flag))

  srv_reg = region.clone_region
  task_scope do |scope|
    srv = scope.spawn(take srv_reg) do |take sr|
      _res = ga_unix.serve_region(sock_path, take sr, 1_u32, 2_u32, stop_addr)
    end

    pump = scope.spawn(take host_ch) do |take hc_in|
      mut hc = take hc_in
      mut rx = Array[UInt8].with_capacity(16384_u64)
      mut bulk_rx_buf = Array[UInt8].new
      mut served: UInt32 = 0_u32
      mut param_info_rpcs: UInt32 = 0_u32
      mut async_pkts: UInt32 = 0_u32
      pump_deadline = ostime.monotonic_ns + 5000000000
      while served < 16_u32 && ostime.monotonic_ns < pump_deadline
        match shm_reg.ring_try_pop_array!(mut hc.cmd_rx, mut rx)
          when Ok(opt) then
            match opt
              when Some(hdr) then
                inline_slice = rx.as_bytes.slice(32_u64, rx.size)
                if (hdr.flags & op.FLAG_BULK_REF) != 0_u16
                  if bref = op.decode_bulk_ref(inline_slice)
                    if brx0 = take hc.bulk_rx
                      mut brx = brx0
                      _r1 = shm_reg.arena_read_copy_out_array!(mut brx, bref, mut bulk_rx_buf)
                      hc.bulk_rx = Some(take brx)
                    end
                  end
                end
                if hdr.opcode == op.OP_CUDA_FUNC_GET_PARAM_INFO
                  param_info_rpcs += 1_u32
                end
                if (hdr.flags & op.FLAG_SYNC_REPLY) != 0_u16
                  rep = mock_cuda_resp(hdr.opcode)
                  if rep.size <= 16000_u64
                    _p1 = shm_reg.ring_try_push_bytes!(mut hc.comp_tx, hdr.opcode, 0_u16, hdr.seq_id, 0_u64, rep.as_bytes)
                  else
                    if btx0 = take hc.bulk_tx
                      mut btx = btx0
                      match shm_reg.arena_try_write_bytes!(mut btx, rep.as_bytes)
                        when Ok(opt_r) then
                          if bref = opt_r
                            rf = op.encode_bulk_ref(bref)
                            mut ra = Array[UInt8].with_capacity(16_u64)
                            for ri in 0...16
                              ra.push!(rf[ri])
                            end
                            _p2 = shm_reg.ring_try_push_bytes!(mut hc.comp_tx, hdr.opcode, op.FLAG_BULK_REF, hdr.seq_id, 0_u64, ra.as_bytes)
                          end
                        when Err(_) then
                      end
                      hc.bulk_tx = Some(take btx)
                    end
                  end
                else
                  async_pkts += 1_u32
                end
                served += 1_u32
              when None then
                sthread.sleep_ms(1)
            end
          when Err(_) then break
        end
      end
      # Must have received ONLY 1 ParamInfo RPC across 2 kernel launches & >= 5 async fire-and-forget packets!
      test.eq!(param_info_rpcs, 1_u32)
      assert(async_pkts >= 5_u32)
    end

    wi = 0
    while wi < 100 && !fs.exists?(sock_path)
      sthread.sleep_ms(5)
      wi += 1
    end
    assert(fs.exists?(sock_path))

    os.set_env!("HELIOS_TRANSPORT", "auto")
    os.set_env!("HELIOS_BROKER_SOCKET", sock_path)
    os.set_env!("HELIOS_HOST_ADDR", "")

    # 1. cuInit(0) auto-connects over SHM broker! (2 RPCs: INIT + DEVICE_GET_COUNT)
    test.eq!(ccu.live_cu_init(0_u32), cc.CUDA_SUCCESS)
    mut cnt: Int32 = 0_i32
    test.eq!(ccu.live_cu_device_get_count(Mem.addr_of(cnt)), cc.CUDA_SUCCESS) # RPC 3
    test.eq!(cnt, 2_i32)

    mut name_buf = Array[UInt8].filled(64, 0_u8)
    test.eq!(ccu.live_cu_device_get_name(name_buf.as_ptr, 64_i32, 0_i32), cc.CUDA_SUCCESS) # RPC 4
    test.eq!(name_buf[0], 72_u8) # 'H' of "Helios SHM CUDA A5000"

    mut ctx: RawPtr = Ffi.null
    test.eq!(ccu.live_cu_ctx_create_v2(Mem.addr_of(ctx), 0_u32, 0_i32), cc.CUDA_SUCCESS) # RPC 5
    test.eq!(Ffi.null?(ctx), false)

    mut dptr: UInt64 = 0_u64
    test.eq!(ccu.live_cu_mem_alloc_v2(Mem.addr_of(dptr), 24576_u64), cc.CUDA_SUCCESS) # RPC 6
    test.eq!(dptr, 0x70001000_u64)

    # 24 KiB sync HtoD + 24 KiB async HtoD (single-copy G2H FLAG_BULK_REF!) + 24 KiB DtoH (H2G FLAG_BULK_REF!)
    mut src_buf = Array[UInt8].filled(24576, 0x77_u8)
    mut dst_buf = Array[UInt8].filled(24576, 0_u8)
    test.eq!(ccu.live_cu_memcpy_htod_v2(dptr, src_buf.as_ptr, 24576_u64), cc.CUDA_SUCCESS) # RPC 7 (sync)
    test.eq!(ccu.live_cu_memcpy_htod_async_v2(dptr, src_buf.as_ptr, 24576_u64, Ffi.null), cc.CUDA_SUCCESS) # RPC 8 (async!)
    test.eq!(ccu.live_cu_memcpy_dtoh_v2(dst_buf.as_ptr, dptr, 24576_u64), cc.CUDA_SUCCESS) # RPC 9 (sync)
    test.eq!(dst_buf[0], 0xEF_u8)
    test.eq!(dst_buf[24575], 0xEF_u8)

    # 2x back-to-back async cuLaunchKernel with kernelParams: ParamInfo MUST be cached after 1st launch!
    mut arg0: UInt64 = dptr
    mut kparams: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
    kparams[0] = ffi.ptr_to_u64(Mem.addr_of(arg0))
    fake_fn = trusted(reason: "non-zero mock CUfunction handle for ParamInfo cache test") do ffi.u64_to_ptr(0x9001_u64) end
    test.eq!(ccu.live_cu_launch_kernel(fake_fn, 1_u32, 1_u32, 1_u32, 32_u32, 1_u32, 1_u32, 0_u32, Ffi.null, Mem.addr_of(kparams), Ffi.null), cc.CUDA_SUCCESS) # RPC 10 (ParamInfo sync) + 11 (Launch async)
    test.eq!(ccu.live_cu_launch_kernel(fake_fn, 2_u32, 1_u32, 1_u32, 32_u32, 1_u32, 1_u32, 0_u32, Ffi.null, Mem.addr_of(kparams), Ffi.null), cc.CUDA_SUCCESS) # RPC 12 (Launch async ONLY - ParamInfo cached!)
    test.eq!(ccu.live_cu_memset_d8_v2(dptr, 0x11_u8, 64_u64), cc.CUDA_SUCCESS) # RPC 13 (async!)
    test.eq!(ccu.live_cu_ctx_synchronize, cc.CUDA_SUCCESS) # RPC 14 (sync barrier!)

    test.eq!(ccu.live_cu_mem_free_v2(dptr), cc.CUDA_SUCCESS) # RPC 15 (async!)
    test.eq!(ccu.live_cu_ctx_destroy_v2(ctx), cc.CUDA_SUCCESS) # RPC 16 (sync)
    ccu.live_cuda_shutdown!

    pump.join
    Atomic.store_i32_release(stop_addr, 1_i32)
    match net.UnixStream.connect(sock_path)
      when Ok(p)  then p.close!
      when Err(_) then
    end
    srv.join
  end
  _rm1 = fs.remove_file(sock_path)
  os.set_env!("HELIOS_BROKER_SOCKET", "")
  assert(tr.connect_raw_shm("/tmp/nonexistent-helios-cuda-shm-test.sock").err?)
  empty_raw = tr.CudaShmRawTransport.new(
    broker_fd: -1_i32, shm_fd: -1_i32, shm_base: 0_u64, shm_len: 0_u64,
    queue_id: 0_u32, max_inline: 0_u32, qt_off: 0_u64,
    cmd_off: 0_u64, cmd_cap: 0_u64, comp_off: 0_u64, comp_cap: 0_u64,
    ba_off: 0_u64, ba_sz: 0_u64, g2h_off: 0_u64, g2h_cap: 0_u64,
    h2g_off: 0_u64, h2g_cap: 0_u64, active_features: 0_u64
  )
  assert(tr.raw_shm_call_cuda_rpc!(empty_raw, rcodec.encode_init_req(0_u32), 1_u64).err?)
  assert(tr.raw_shm_call_cuda_rpc_into_scratch!(empty_raw, rcodec.encode_init_req(0_u32), 1_u64, 0_u64, 0_u64).err?)
  test.eq!(tr.cuda_shm_max_chunk_bytes(empty_raw), tr.DEFAULT_SHM_MAX_CHUNK_BYTES)
  test.eq!(tr.raw_shm_send_cuda_async!(empty_raw, rcodec.encode_init_req(0_u32), 1_u64), cc.CUDA_ERROR_NOT_INITIALIZED)
  test.eq!(tr.raw_shm_send_cuda_raw_ptr!(empty_raw, op.OP_CUDA_LAUNCH_KERNEL, 1_u64, 0_u64, 60_u64), cc.CUDA_ERROR_NOT_INITIALIZED)
  mut dummy_seq: UInt64 = 1_u64
  assert(tr.raw_shm_send_cuda_htod_raw!(empty_raw, 1_u64, 0x1000_u64, None, Ffi.null, 64_u64, mut dummy_seq).err?)
  assert(tr.raw_shm_recv_cuda_dtoh_raw!(empty_raw, 1_u64, 0x1000_u64, None, Ffi.null, 64_u64, mut dummy_seq, 0_u64, 0_u64).err?)
  assert(cso.cuda_resp_data_slice_ok?(73_u64, 64_u64))
  assert(!cso.cuda_resp_data_slice_ok?(72_u64, 64_u64))
  mut borrowed = tr.CudaTransportClient.from_raw_shm(empty_raw, 1_u64)
  test.eq!(borrowed.kind, tr.TRANSPORT_SHM)
  _ = borrowed.into_raw_tcp_fd!
  mut borrowed_sc = tr.CudaTransportClient.from_raw_shm_with_scratch(empty_raw, 2_u64, 0_u64, 0_u64)
  test.eq!(borrowed_sc.call_cuda_async!(rcodec.encode_init_req(0_u32)), cc.CUDA_ERROR_NOT_INITIALIZED)
  _ = borrowed_sc.into_raw_tcp_fd!
  # Direct codec coverage for encode_memcpy_htod_header & encode_launch_kernel_raw_ptrs
  hhdr_sync = rcodec.encode_memcpy_htod_header(1_u64, 0x1000_u64, None, 256_u32)
  test.eq!(hhdr_sync.size, 20_u64)
  hhdr_async = rcodec.encode_memcpy_htod_header(1_u64, 0x1000_u64, Some(9_u64), 256_u32)
  test.eq!(hhdr_async.size, 28_u64)
  mut psz = Array[UInt32].with_capacity(1_u64)
  psz.push!(8_u32)
  mut karg: UInt64 = 0xCAFE_u64
  mut kptrs: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
  kptrs[0] = ffi.ptr_to_u64(Mem.addr_of(karg))
  match rcodec.encode_launch_kernel_raw_ptrs(1_u64, 2_u64, 1_u32, 1_u32, 1_u32, 32_u32, 1_u32, 1_u32, 0_u32, 0_u64, 1_u32, psz, Mem.addr_of(kptrs))
    when Ok(kpkt) then test.eq!(kpkt.payload.size, 72_u64)
    when Err(_)   then assert(false)
  end
  # Audit regressions:
  # 1. cuGetProcAddress_v2 MUST return CUDA_SUCCESS with *p_status = 1 (SYMBOL_NOT_FOUND) for missing symbols
  bad_sym = cstr_buf("cuDoesNotExistAtAll")
  mut gpa_fn: RawPtr = Ffi.null
  mut gpa_status: UInt32 = 99_u32
  test.eq!(ccu.live_cu_get_proc_address_v2(bad_sym.as_ptr, Mem.addr_of(gpa_fn), 12000_i32, 0_u64, Mem.addr_of(gpa_status)), cc.CUDA_SUCCESS)
  test.eq!(gpa_status, 1_u32)
  assert(Ffi.null?(gpa_fn))
  # 2. cuda_shm_max_chunk_bytes clamps to max_inline - 256 when BulkArena is absent
  inline_only_raw = tr.CudaShmRawTransport.new(
    broker_fd: -1_i32, shm_fd: -1_i32, shm_base: 0_u64, shm_len: 0_u64,
    queue_id: 0_u32, max_inline: 65536_u32, qt_off: 0_u64,
    cmd_off: 0_u64, cmd_cap: 65536_u64, comp_off: 0_u64, comp_cap: 65536_u64,
    ba_off: 0_u64, ba_sz: 0_u64, g2h_off: 0_u64, g2h_cap: 0_u64,
    h2g_off: 0_u64, h2g_cap: 0_u64, active_features: 0_u64
  )
  assert(tr.cuda_shm_max_chunk_bytes(inline_only_raw) <= 65280_u64)
  tr.raw_shm_close!(empty_raw)
end

def main -> Int32
  test_all_86_cdylib_cuda_pub_defs!
  test_cdylib_cuda_live_shm_broker_and_bulk_arena!
  0_i32
end

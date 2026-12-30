# WDDM Guest Tests — Pure-Demantoid Chaos & KMD Escape Validation Binary (`test_wddm_chaos.exe`)
# Owns:    100x swapchain ResizeBuffers storm (incl. odd-pitch 1366x768), abrupt child-process
#          TerminateProcess GPU cleanup check (via self-spawned `--child-worker`), and live
#          gdi32!D3DKMTEscape `ESC_QUERY_SHM_INFO` ('HLES' header) sanity check.
# Failure: Emits deterministic JSON summary with exact failure metrics and exits 1 without hanging.

module WddmGuestTestChaos
freestanding

import validation as val
import win_dxgi_d3d_abi as wabi
import win_common as wc

extern_spec("d3d11", link: "d3d11", allocator: :none, cc: :system)
  def d3d11_create_device(
    borrows p_adapter: RawPtr,
    driver_type: UInt32,
    borrows software: RawPtr,
    flags: UInt32,
    borrows p_fls: RawPtr,
    num_fls: UInt32,
    sdk_version: UInt32,
    borrows_mut pp_dev: RawPtr,
    borrows_mut p_fl: RawPtr,
    borrows_mut pp_ctx: RawPtr
  ) -> Int32 as "D3D11CreateDevice"
end

#[panic_handler]
def chaos_test_panic(_msg: StrView, _file: StrView, _line: Int32) -> Never
  _ = trusted(reason: "freestanding console exit on panic") do
    wc.kernel32.exit_process(2_u32)
    0_i32
  end
  while true
  end
end

struct ChaosRunState
  pass: Bool
  vendor_id: UInt32
  resize_ok: UInt32
  child_kills_ok: UInt32
  post_kill_present_ok: Bool
  escape_ntstatus: UInt32
  escape_hdr_status: UInt32
  escape_ok: Bool
  shm_bytes: UInt64
  queue_count: UInt32
  last_hr: UInt32
end

# Child-worker mode: allocates live D3D11 textures so abrupt TerminateProcess tests KMD VAD/VRAM cleanup.
trusted def run_child_worker
  mut req_fls: FixedArray[UInt32, 2] = FixedArray.filled(0_u32)
  req_fls[0] = val.D3D_FEATURE_LEVEL_11_1
  req_fls[1] = val.D3D_FEATURE_LEVEL_11_0
  mut dev: RawPtr = Ffi.null
  mut ctx: RawPtr = Ffi.null
  mut out_fl: UInt32 = 0_u32
  hr = d3d11.d3d11_create_device(
    Ffi.null, 1_u32, Ffi.null, 0_u32, Mem.addr_of(req_fls), 2_u32, 7_u32,
    Mem.addr_of(dev), Mem.addr_of(out_fl), Mem.addr_of(ctx)
  )
  mut tex: RawPtr = Ffi.null
  if hr >= 0_i32 && !Ffi.null?(dev)
    mut desc = wabi.D3d11Texture2dDesc.new(
      width: 1024_u32, height: 1024_u32, mip_levels: 1_u32, array_size: 1_u32,
      format: 28_u32, sample_desc: wabi.DxgiSampleDesc.new(count: 1_u32, quality: 0_u32),
      usage: 0_u32, bind_flags: 0x20_u32, cpu_access_flags: 0_u32, misc_flags: 0_u32
    )
    _ = Ffi.call_system[Int32](wc.com_vtable_fn(dev, 5), dev, Mem.addr_of(desc), Ffi.null, Mem.addr_of(tex))
  end
  # Hold GPU allocation alive until parent invokes TerminateProcess (max 15s failsafe)
  mut ticks: UInt32 = 0_u32
  while ticks < 300_u32
    wc.kernel32.sleep(50_u32)
    ticks += 1_u32
  end
  wc.com_release(tex)
  wc.com_release(ctx)
  wc.com_release(dev)
  wc.kernel32.exit_process(0_u32)
end

trusted def run_resize_storm!(dev: RawPtr, ctx: RawPtr, sc: RawPtr) -> UInt32
  mut ok_count: UInt32 = 0_u32
  mut iid_tex = wabi.iid_id3d11_texture2d()
  mut clr: FixedArray[UInt32, 4] = FixedArray.filled(0_u32)
  clr[0] = 0x3E80_8081_u32
  clr[1] = 0x3F00_8081_u32
  clr[2] = 0x3F40_C0C1_u32
  clr[3] = 0x3F80_0000_u32
  mut iter: UInt32 = 0_u32
  while iter < val.CHAOS_RESIZE_ITERATIONS
    w = val.chaos_resize_dim_w(iter)
    h = val.chaos_resize_dim_h(iter)
    hr_r = Ffi.call_system[Int32](wc.com_vtable_fn(sc, 13), sc, 2_u32, w, h, 28_u32, 0_u32)
    break if hr_r < 0_i32
    mut bb: RawPtr = Ffi.null
    hr_bb = Ffi.call_system[Int32](wc.com_vtable_fn(sc, 9), sc, 0_u32, Mem.addr_of(iid_tex), Mem.addr_of(bb))
    if hr_bb >= 0_i32 && !Ffi.null?(bb)
      mut rtv: RawPtr = Ffi.null
      hr_rtv = Ffi.call_system[Int32](wc.com_vtable_fn(dev, 9), dev, bb, Ffi.null, Mem.addr_of(rtv))
      if hr_rtv >= 0_i32 && !Ffi.null?(rtv)
        Ffi.call_system[Void](wc.com_vtable_fn(ctx, 50), ctx, rtv, Mem.addr_of(clr))
        wc.com_release(rtv)
      end
      wc.com_release(bb)
    end
    hr_p = Ffi.call_system[Int32](wc.com_vtable_fn(sc, 8), sc, 0_u32, 0_u32)
    break if hr_p < 0_i32
    ok_count += 1_u32
    iter += 1_u32
  end
  ok_count
end

trusted def run_child_terminate_check -> UInt32
  mut exe_path: FixedArray[UInt8, 320] = FixedArray.filled(0_u8)
  n = wc.kernel32.get_module_file_name_a(Ffi.null, Mem.addr_of(exe_path), 310_u32)
  return 0_u32 if n == 0_u32
  mut cmd_buf: FixedArray[UInt8, 384] = FixedArray.filled(0_u8)
  Mem.volatile_write_u8(Ffi.ptr_add(Mem.addr_of(cmd_buf), 0), 34_u8)
  mut i: Int64 = 0
  while i < n.to_i64 && i < 310
    Mem.volatile_write_u8(Ffi.ptr_add(Mem.addr_of(cmd_buf), i + 1), exe_path[i])
    i += 1
  end
  wc.copy_sv_cstr!(Ffi.ptr_add(Mem.addr_of(cmd_buf), i + 1), 384 - (i + 1), "\" --child-worker")

  mut kills_ok: UInt32 = 0_u32
  mut k: UInt32 = 0_u32
  while k < val.CHAOS_CHILD_KILL_ITERATIONS
    mut si = wabi.WinStartupInfoA.new(
      cb: Mem.size_of[wabi.WinStartupInfoA]().to_u32,
      lp_reserved: Ffi.null, lp_desktop: Ffi.null, lp_title: Ffi.null,
      dw_x: 0_u32, dw_y: 0_u32, dw_x_size: 0_u32, dw_y_size: 0_u32,
      dw_x_count_chars: 0_u32, dw_y_count_chars: 0_u32, dw_fill_attribute: 0_u32,
      dw_flags: 0_u32, w_show_window: 0_u16, cb_reserved2: 0_u16,
      lp_reserved2: Ffi.null, h_std_input: Ffi.null, h_std_output: Ffi.null, h_std_error: Ffi.null
    )
    mut pi = wabi.WinProcessInformation.new(
      h_process: Ffi.null, h_thread: Ffi.null, dw_process_id: 0_u32, dw_thread_id: 0_u32
    )
    created = wc.kernel32.create_process_a(
      Ffi.null, Mem.addr_of(cmd_buf), Ffi.null, Ffi.null, 0_i32, 0x0800_0000_u32,
      Ffi.null, Ffi.null, Mem.addr_of(si), Mem.addr_of(pi)
    )
    if created != 0_i32 && !Ffi.null?(pi.h_process)
      wc.kernel32.sleep(200_u32)
      term_ok = wc.kernel32.terminate_process(pi.h_process, 0xDEAD_u32)
      wait_rc = wc.kernel32.wait_for_single_object(pi.h_process, 5000_u32)
      if term_ok != 0_i32 && wait_rc == 0_u32
        kills_ok += 1_u32
      end
      _ = wc.kernel32.close_handle(pi.h_thread)
      _ = wc.kernel32.close_handle(pi.h_process)
    end
    k += 1_u32
  end
  kills_ok
end

trusted def run_d3dkmt_escape_check!(luid: wabi.WinLuid, st: ChaosRunState) -> ChaosRunState
  mut res = st
  mut dll_name: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
  mut fn_open: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
  mut fn_esc: FixedArray[UInt8, 24] = FixedArray.filled(0_u8)
  mut fn_close: FixedArray[UInt8, 24] = FixedArray.filled(0_u8)
  wc.copy_sv_cstr!(Mem.addr_of(dll_name), 16, "gdi32.dll")
  wc.copy_sv_cstr!(Mem.addr_of(fn_open), 32, "D3DKMTOpenAdapterFromLuid")
  wc.copy_sv_cstr!(Mem.addr_of(fn_esc), 24, "D3DKMTEscape")
  wc.copy_sv_cstr!(Mem.addr_of(fn_close), 24, "D3DKMTCloseAdapter")

  h_gdi = wc.kernel32.load_library_a(Mem.addr_of(dll_name))
  return res if Ffi.null?(h_gdi)
  pfn_open = wc.kernel32.get_proc_address(h_gdi, Mem.addr_of(fn_open))
  pfn_esc = wc.kernel32.get_proc_address(h_gdi, Mem.addr_of(fn_esc))
  pfn_close = wc.kernel32.get_proc_address(h_gdi, Mem.addr_of(fn_close))
  return res if Ffi.null?(pfn_open) || Ffi.null?(pfn_esc) || Ffi.null?(pfn_close)

  mut open_arg = wabi.D3dKmtOpenAdapterFromLuid.new(adapter_luid: luid, h_adapter: 0_u32)
  nt_open = Ffi.call_system[Int32](pfn_open, Mem.addr_of(open_arg))
  if nt_open < 0_i32 || open_arg.h_adapter == 0_u32
    res.escape_ntstatus = nt_open.to_u32
    return res
  end

  mut payload = wabi.HeliosKmdEscapeQueryShmInfo.new(
    header: wabi.HeliosKmdEscapeHeader.new(
      magic: val.HELIOS_KMD_ESCAPE_MAGIC,
      version: val.HELIOS_KMD_ESCAPE_VERSION,
      opcode: val.ESC_QUERY_SHM_INFO,
      payload_size: val.ESC_QUERY_SHM_INFO_SIZE,
      status: 0_i32,
      flags: 0_u32
    ),
    total_shm_size: 0_u64, queue_count: 0_u32, kmd_reserved_queues: 0_u32,
    coherent_heap_offset: 0_u64, coherent_heap_size: 0_u64, host_features: 0_u64
  )
  mut esc = wabi.D3dKmtEscape.new(
    h_adapter: open_arg.h_adapter, h_device: 0_u32, esc_type: 0_u32, flags: 0_u32,
    p_private_driver_data: Mem.addr_of(payload),
    private_driver_data_size: val.ESC_QUERY_SHM_INFO_SIZE,
    h_context: 0_u32
  )
  nt_esc = Ffi.call_system[Int32](pfn_esc, Mem.addr_of(esc))
  res.escape_ntstatus = nt_esc.to_u32
  res.escape_hdr_status = payload.header.status.to_u32
  res.shm_bytes = payload.total_shm_size
  res.queue_count = payload.queue_count
  res.escape_ok = val.escape_query_shm_valid?(
    nt_esc, payload.header.magic, payload.header.version,
    payload.header.payload_size, payload.header.status,
    payload.total_shm_size, payload.queue_count
  )

  mut close_arg = wabi.D3dKmtCloseAdapter.new(h_adapter: open_arg.h_adapter)
  _ = Ffi.call_system[Int32](pfn_close, Mem.addr_of(close_arg))
  res
end

trusted def run_chaos_suite -> ChaosRunState
  mut st = ChaosRunState.new(
    pass: false, vendor_id: 0_u32, resize_ok: 0_u32, child_kills_ok: 0_u32,
    post_kill_present_ok: false, escape_ntstatus: 0xFFFF_FFFF_u32, escape_hdr_status: 0xFFFF_FFFF_u32,
    escape_ok: false, shm_bytes: 0_u64, queue_count: 0_u32, last_hr: 0_u32
  )
  mut req_fls: FixedArray[UInt32, 2] = FixedArray.filled(0_u32)
  req_fls[0] = val.D3D_FEATURE_LEVEL_11_1
  req_fls[1] = val.D3D_FEATURE_LEVEL_11_0
  mut dev: RawPtr = Ffi.null
  mut ctx: RawPtr = Ffi.null
  mut out_fl: UInt32 = 0_u32
  hr_dev = d3d11.d3d11_create_device(
    Ffi.null, 1_u32, Ffi.null, 0_u32, Mem.addr_of(req_fls), 2_u32, 7_u32,
    Mem.addr_of(dev), Mem.addr_of(out_fl), Mem.addr_of(ctx)
  )
  if hr_dev < 0_i32 || Ffi.null?(dev) || Ffi.null?(ctx)
    st.last_hr = hr_dev.to_u32
    return st
  end

  mut dxgi_dev: RawPtr = Ffi.null
  mut iid_dev = wabi.iid_idxgi_device()
  mut adapter: RawPtr = Ffi.null
  mut factory: RawPtr = Ffi.null
  mut luid = wabi.WinLuid.new(low_part: 0_u32, high_part: 0_i32)
  if Ffi.call_system[Int32](wc.com_vtable_fn(dev, 0), dev, Mem.addr_of(iid_dev), Mem.addr_of(dxgi_dev)) >= 0_i32 && !Ffi.null?(dxgi_dev)
    _ = Ffi.call_system[Int32](wc.com_vtable_fn(dxgi_dev, 7), dxgi_dev, Mem.addr_of(adapter))
    if !Ffi.null?(adapter)
      mut desc = wabi.DxgiAdapterDesc.new(
        description: FixedArray.filled(0_u16), vendor_id: 0_u32, device_id: 0_u32, sub_sys_id: 0_u32, revision: 0_u32,
        dedicated_video_memory: Ffi.null, dedicated_system_memory: Ffi.null, shared_system_memory: Ffi.null,
        adapter_luid: wabi.WinLuid.new(low_part: 0_u32, high_part: 0_i32)
      )
      if Ffi.call_system[Int32](wc.com_vtable_fn(adapter, 8), adapter, Mem.addr_of(desc)) >= 0_i32
        st.vendor_id = desc.vendor_id
        luid = desc.adapter_luid
      end
      mut iid_fac = wabi.iid_idxgi_factory1()
      _ = Ffi.call_system[Int32](wc.com_vtable_fn(adapter, 6), adapter, Mem.addr_of(iid_fac), Mem.addr_of(factory))
    end
  end

  # 1. Rapid 100x swapchain ResizeBuffers storm
  hwnd = wc.create_hidden_window("HeliosChaosWnd", 1280_i32, 720_i32)
  mut sc: RawPtr = Ffi.null
  if !Ffi.null?(factory) && !Ffi.null?(hwnd)
    mut sc_desc = wabi.DxgiSwapChainDesc.new(
      buffer_desc: wabi.DxgiModeDesc.new(
        width: 1280_u32, height: 720_u32,
        refresh_rate: wabi.DxgiRational.new(numerator: 60_u32, denominator: 1_u32),
        format: 28_u32, scanline_ordering: 0_u32, scaling: 0_u32
      ),
      sample_desc: wabi.DxgiSampleDesc.new(count: 1_u32, quality: 0_u32),
      buffer_usage: 0x20_u32, buffer_count: 2_u32, output_window: hwnd,
      windowed: 1_i32, swap_effect: 0_u32, flags: 0_u32
    )
    if Ffi.call_system[Int32](wc.com_vtable_fn(factory, 10), factory, dev, Mem.addr_of(sc_desc), Mem.addr_of(sc)) >= 0_i32 && !Ffi.null?(sc)
      st.resize_ok = run_resize_storm!(dev, ctx, sc)
    end
  end

  # 2. Abrupt child-process TerminateProcess GPU cleanup check + post-kill Present sanity
  st.child_kills_ok = run_child_terminate_check()
  if !Ffi.null?(sc)
    st.post_kill_present_ok = Ffi.call_system[Int32](wc.com_vtable_fn(sc, 8), sc, 0_u32, 0_u32) >= 0_i32
  end

  # 3. Live D3DKMTEscape ESC_QUERY_SHM_INFO ('HLES' header) check
  st = run_d3dkmt_escape_check!(luid, st)

  wc.com_release(sc)
  if !Ffi.null?(hwnd)
    _ = wc.user32.destroy_window(hwnd)
  end
  wc.com_release(factory)
  wc.com_release(adapter)
  wc.com_release(dxgi_dev)
  wc.com_release(ctx)
  wc.com_release(dev)

  st.pass = val.is_helios_hardware_adapter?(st.vendor_id) &&
    st.resize_ok == val.CHAOS_RESIZE_ITERATIONS &&
    st.child_kills_ok == val.CHAOS_CHILD_KILL_ITERATIONS &&
    st.post_kill_present_ok &&
    st.escape_ok
  st
end

#[export("mainCRTStartup", cc: "c")]
pub def main_crt_startup
  trusted(reason: "freestanding Windows console chaos test entrypoint") do
    cmd = wc.kernel32.get_command_line_a()
    if wc.cstr_contains_substr?(cmd, "--child-worker")
      run_child_worker()
    end
    st = run_chaos_suite()
    mut jb = val.JsonBuf.create()
    jb.push_str!("{\"test\":\"wddm_chaos\",\"arch\":")
    jb.push_json_quoted!(wc.arch_str())
    jb.push_str!(",\"pass\":")
    jb.push_bool!(st.pass)
    jb.push_str!(",\"vendor_id\":")
    jb.push_hex32_quoted!(st.vendor_id)
    jb.push_str!(",\"resize_iters\":")
    jb.push_u64!(st.resize_ok.to_u64)
    jb.push_str!(",\"child_kills\":")
    jb.push_u64!(st.child_kills_ok.to_u64)
    jb.push_str!(",\"post_kill_present_ok\":")
    jb.push_bool!(st.post_kill_present_ok)
    jb.push_str!(",\"escape_ok\":")
    jb.push_bool!(st.escape_ok)
    jb.push_str!(",\"escape_ntstatus\":")
    jb.push_hex32_quoted!(st.escape_ntstatus)
    jb.push_str!(",\"escape_hdr_status\":")
    jb.push_hex32_quoted!(st.escape_hdr_status)
    jb.push_str!(",\"shm_bytes\":")
    jb.push_u64!(st.shm_bytes)
    jb.push_str!(",\"queue_count\":")
    jb.push_u64!(st.queue_count.to_u64)
    jb.push_byte!(125_u8)
    wc.exit_with_json(st.pass, Mem.addr_of(jb.data), jb.len.to_u32)
  end
end

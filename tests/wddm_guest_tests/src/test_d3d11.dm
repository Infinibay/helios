# WDDM Guest Tests — Pure-Demantoid D3D11 Hardware Validation Binary (`test_d3d11{,_32}.exe`)
# Owns:    D3D11CreateDevice(HARDWARE), VendorId==0x4859 (!=0x1414), FL>=11_0, RT + dynamic VB
#          (MAP_WRITE_DISCARD), clear + HLSL triangle draw, staging RGBA readback, DXGI Present.
# Flow:    Freestanding Win64/Win32 console `.exe` emitting deterministic JSON and exit 0/1.
# Failure: Records failing step & HRESULT in JSON summary and exits 1 without crashing.

module WddmGuestTestD3d11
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

extern_spec("d3dcompiler_47", link: "d3dcompiler_47", allocator: :none, cc: :system)
  def d3d_compile(
    borrows p_src: RawPtr,
    src_len: RawPtr,
    borrows p_name: RawPtr,
    borrows p_defs: RawPtr,
    borrows p_inc: RawPtr,
    borrows p_entry: RawPtr,
    borrows p_target: RawPtr,
    flags1: UInt32,
    flags2: UInt32,
    borrows_mut pp_code: RawPtr,
    borrows_mut pp_err: RawPtr
  ) -> Int32 as "D3DCompile"
end

#[panic_handler]
def d3d11_test_panic(_msg: StrView, _file: StrView, _line: Int32) -> Never
  _ = trusted(reason: "freestanding console exit on panic") do
    wc.kernel32.exit_process(2_u32)
    0_i32
  end
  while true
  end
end

struct D3d11RunState
  pass: Bool
  vendor_id: UInt32
  device_id: UInt32
  feature_level: UInt32
  clear_rgba: UInt32
  draw_rgba: UInt32
  grad_r: UInt32
  grad_g: UInt32
  grad_b: UInt32
  grad_c: UInt32
  grad_ok: Bool
  present_hr: UInt32
  last_hr: UInt32
  stage_ok: UInt32
end

trusted def compile_hlsl_blob(src: StrView, entry: StrView, target: StrView) -> RawPtr
  return Ffi.null if src.len <= 0 || src.len >= 512
  mut src_buf: FixedArray[UInt8, 512] = FixedArray.filled(0_u8)
  mut entry_buf: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
  mut tgt_buf: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
  wc.copy_sv_cstr!(Mem.addr_of(src_buf), 512, src)
  wc.copy_sv_cstr!(Mem.addr_of(entry_buf), 32, entry)
  wc.copy_sv_cstr!(Mem.addr_of(tgt_buf), 16, target)
  mut blob: RawPtr = Ffi.null
  mut err_blob: RawPtr = Ffi.null
  hr = d3dcompiler_47.d3d_compile(
    Mem.addr_of(src_buf),
    Ffi.ptr_add(Ffi.null, src.len),
    Ffi.null,
    Ffi.null,
    Ffi.null,
    Mem.addr_of(entry_buf),
    Mem.addr_of(tgt_buf),
    0_u32,
    0_u32,
    Mem.addr_of(blob),
    Mem.addr_of(err_blob)
  )
  wc.com_release(err_blob)
  if hr < 0_i32
    wc.com_release(blob)
    Ffi.null
  else
    blob
  end
end

trusted def write_vert_pos_col!(p: RawPtr, off: Int64, x: UInt32, y: UInt32, r: UInt32, g: UInt32, b: UInt32)
  Mem.volatile_write_u32(Ffi.ptr_add(p, off + 0), x)
  Mem.volatile_write_u32(Ffi.ptr_add(p, off + 4), y)
  Mem.volatile_write_u32(Ffi.ptr_add(p, off + 8), 0x0000_0000_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p, off + 12), 0x3F80_0000_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p, off + 16), r)
  Mem.volatile_write_u32(Ffi.ptr_add(p, off + 20), g)
  Mem.volatile_write_u32(Ffi.ptr_add(p, off + 24), b)
  Mem.volatile_write_u32(Ffi.ptr_add(p, off + 28), 0x3F80_0000_u32)
end

trusted def populate_dynamic_triangle_vb!(ctx: RawPtr, vb: RawPtr) -> Bool
  mut mapped = wabi.D3d11MappedSubresource.new(p_data: Ffi.null, row_pitch: 0_u32, depth_pitch: 0_u32)
  pfn_map = wc.com_vtable_fn(ctx, 14)
  hr = Ffi.call_system[Int32](pfn_map, ctx, vb, 0_u32, 4_u32, 0_u32, Mem.addr_of(mapped))
  return false if hr < 0_i32 || Ffi.null?(mapped.p_data)
  # 3 vertices x (float4 pos + float4 col): V0 Top Red, V1 BR Green, V2 BL Blue
  # IEEE 754 bits: 0.0=0x0, 0.8=0x3F4CCCCD, -0.8=0xBF4CCCCD, 1.0=0x3F800000
  p = mapped.p_data
  write_vert_pos_col!(p, 0, 0x0000_0000_u32, 0x3F4C_CCCD_u32, 0x3F80_0000_u32, 0x0000_0000_u32, 0x0000_0000_u32)
  write_vert_pos_col!(p, 32, 0x3F4C_CCCD_u32, 0xBF4C_CCCD_u32, 0x0000_0000_u32, 0x3F80_0000_u32, 0x0000_0000_u32)
  write_vert_pos_col!(p, 64, 0xBF4C_CCCD_u32, 0xBF4C_CCCD_u32, 0x0000_0000_u32, 0x0000_0000_u32, 0x3F80_0000_u32)
  Ffi.call_system[Void](wc.com_vtable_fn(ctx, 15), ctx, vb, 0_u32)
  true
end

trusted def bind_and_draw_triangle!(
  dev: RawPtr,
  ctx: RawPtr,
  rtv: RawPtr,
  vb: RawPtr
)
  hlsl: StrView = "struct VI{float4 p:POSITION;float4 c:COLOR;};struct VO{float4 p:SV_POSITION;float4 c:COLOR;};VO VSMain(VI i){VO o;o.p=i.p;o.c=i.c;return o;}float4 PSMain(VO i):SV_TARGET{return i.c;}"
  vs_blob = compile_hlsl_blob(hlsl, "VSMain", "vs_4_0")
  ps_blob = compile_hlsl_blob(hlsl, "PSMain", "ps_4_0")
  mut vs: RawPtr = Ffi.null
  mut ps: RawPtr = Ffi.null
  mut il: RawPtr = Ffi.null
  if !Ffi.null?(vs_blob) && !Ffi.null?(ps_blob)
    vs_ptr = Ffi.call_system[RawPtr](wc.com_vtable_fn(vs_blob, 3), vs_blob)
    vs_sz = Ffi.call_system[RawPtr](wc.com_vtable_fn(vs_blob, 4), vs_blob)
    ps_ptr = Ffi.call_system[RawPtr](wc.com_vtable_fn(ps_blob, 3), ps_blob)
    ps_sz = Ffi.call_system[RawPtr](wc.com_vtable_fn(ps_blob, 4), ps_blob)
    _ = Ffi.call_system[Int32](wc.com_vtable_fn(dev, 12), dev, vs_ptr, vs_sz, Ffi.null, Mem.addr_of(vs))
    _ = Ffi.call_system[Int32](wc.com_vtable_fn(dev, 15), dev, ps_ptr, ps_sz, Ffi.null, Mem.addr_of(ps))
    mut sem_pos: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
    mut sem_col: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
    wc.copy_sv_cstr!(Mem.addr_of(sem_pos), 16, "POSITION")
    wc.copy_sv_cstr!(Mem.addr_of(sem_col), 16, "COLOR")
    ied0 = wabi.D3d11InputElementDesc.new(
      semantic_name: Mem.addr_of(sem_pos), semantic_index: 0_u32, format: 2_u32,
      input_slot: 0_u32, aligned_byte_offset: 0_u32, input_slot_class: 0_u32, instance_data_step_rate: 0_u32
    )
    mut ieds: FixedArray[wabi.D3d11InputElementDesc, 2] = FixedArray.filled(ied0)
    ieds[1] = wabi.D3d11InputElementDesc.new(
      semantic_name: Mem.addr_of(sem_col), semantic_index: 0_u32, format: 2_u32,
      input_slot: 0_u32, aligned_byte_offset: 16_u32, input_slot_class: 0_u32, instance_data_step_rate: 0_u32
    )
    _ = Ffi.call_system[Int32](wc.com_vtable_fn(dev, 11), dev, Mem.addr_of(ieds), 2_u32, vs_ptr, vs_sz, Mem.addr_of(il))
  end

  mut clr: FixedArray[UInt32, 4] = FixedArray.filled(0_u32)
  clr[0] = 0x3E00_8081_u32
  clr[1] = 0x3E80_8081_u32
  clr[2] = 0x3F00_8081_u32
  clr[3] = 0x3F80_0000_u32
  Ffi.call_system[Void](wc.com_vtable_fn(ctx, 50), ctx, rtv, Mem.addr_of(clr))
  if !Ffi.null?(vs) && !Ffi.null?(ps) && !Ffi.null?(il)
    mut rtv_slot: RawPtr = rtv
    mut vb_slot: RawPtr = vb
    mut stride: UInt32 = 32_u32
    mut offset: UInt32 = 0_u32
    mut vp = wabi.D3d11Viewport.new(
      top_left_x: 0.0_f32, top_left_y: 0.0_f32, width: 256.0_f32, height: 256.0_f32,
      min_depth: 0.0_f32, max_depth: 1.0_f32
    )
    Ffi.call_system[Void](wc.com_vtable_fn(ctx, 33), ctx, 1_u32, Mem.addr_of(rtv_slot), Ffi.null)
    Ffi.call_system[Void](wc.com_vtable_fn(ctx, 44), ctx, 1_u32, Mem.addr_of(vp))
    Ffi.call_system[Void](wc.com_vtable_fn(ctx, 17), ctx, il)
    Ffi.call_system[Void](wc.com_vtable_fn(ctx, 18), ctx, 0_u32, 1_u32, Mem.addr_of(vb_slot), Mem.addr_of(stride), Mem.addr_of(offset))
    Ffi.call_system[Void](wc.com_vtable_fn(ctx, 24), ctx, 4_u32)
    Ffi.call_system[Void](wc.com_vtable_fn(ctx, 11), ctx, vs, Ffi.null, 0_u32)
    Ffi.call_system[Void](wc.com_vtable_fn(ctx, 9), ctx, ps, Ffi.null, 0_u32)
    Ffi.call_system[Void](wc.com_vtable_fn(ctx, 13), ctx, 3_u32, 0_u32)
  end
  wc.com_release(il)
  wc.com_release(ps)
  wc.com_release(vs)
  wc.com_release(ps_blob)
  wc.com_release(vs_blob)
end

trusted def draw_and_readback_d3d11!(
  dev: RawPtr,
  ctx: RawPtr,
  st: D3d11RunState
) -> D3d11RunState
  mut res = st
  mut rt_desc = wabi.D3d11Texture2dDesc.new(
    width: 256_u32, height: 256_u32, mip_levels: 1_u32, array_size: 1_u32,
    format: 28_u32, sample_desc: wabi.DxgiSampleDesc.new(count: 1_u32, quality: 0_u32),
    usage: 0_u32, bind_flags: 0x28_u32, cpu_access_flags: 0_u32, misc_flags: 0_u32
  )
  mut rt_tex: RawPtr = Ffi.null
  hr_rt = Ffi.call_system[Int32](wc.com_vtable_fn(dev, 5), dev, Mem.addr_of(rt_desc), Ffi.null, Mem.addr_of(rt_tex))
  if hr_rt < 0_i32 || Ffi.null?(rt_tex)
    res.last_hr = hr_rt.to_u32
    return res
  end
  mut rtv: RawPtr = Ffi.null
  hr_rtv = Ffi.call_system[Int32](wc.com_vtable_fn(dev, 9), dev, rt_tex, Ffi.null, Mem.addr_of(rtv))
  mut stg_desc = wabi.D3d11Texture2dDesc.new(
    width: 256_u32, height: 256_u32, mip_levels: 1_u32, array_size: 1_u32,
    format: 28_u32, sample_desc: wabi.DxgiSampleDesc.new(count: 1_u32, quality: 0_u32),
    usage: 3_u32, bind_flags: 0_u32, cpu_access_flags: 0x20000_u32, misc_flags: 0_u32
  )
  mut stg_tex: RawPtr = Ffi.null
  hr_stg = Ffi.call_system[Int32](wc.com_vtable_fn(dev, 5), dev, Mem.addr_of(stg_desc), Ffi.null, Mem.addr_of(stg_tex))
  mut vb_desc = wabi.D3d11BufferDesc.new(
    byte_width: 96_u32, usage: 2_u32, bind_flags: 1_u32,
    cpu_access_flags: 0x10000_u32, misc_flags: 0_u32, structure_byte_stride: 0_u32
  )
  mut vb: RawPtr = Ffi.null
  hr_vb = Ffi.call_system[Int32](wc.com_vtable_fn(dev, 3), dev, Mem.addr_of(vb_desc), Ffi.null, Mem.addr_of(vb))
  if hr_rtv < 0_i32 || hr_stg < 0_i32 || hr_vb < 0_i32 || !populate_dynamic_triangle_vb!(ctx, vb)
    res.last_hr = if hr_rtv < 0_i32 then hr_rtv.to_u32 elsif hr_stg < 0_i32 then hr_stg.to_u32 else hr_vb.to_u32 end
    wc.com_release(vb)
    wc.com_release(stg_tex)
    wc.com_release(rtv)
    wc.com_release(rt_tex)
    return res
  end

  bind_and_draw_triangle!(dev, ctx, rtv, vb)

  Ffi.call_system[Void](wc.com_vtable_fn(ctx, 47), ctx, stg_tex, rt_tex)
  mut mapped = wabi.D3d11MappedSubresource.new(p_data: Ffi.null, row_pitch: 0_u32, depth_pitch: 0_u32)
  hr_m = Ffi.call_system[Int32](wc.com_vtable_fn(ctx, 14), ctx, stg_tex, 0_u32, 1_u32, 0_u32, Mem.addr_of(mapped))
  if hr_m >= 0_i32 && !Ffi.null?(mapped.p_data)
    rp = mapped.row_pitch.to_i64
    res.clear_rgba = Mem.volatile_read_u32(Ffi.ptr_add(mapped.p_data, 2 * rp + 8))
    res.grad_r = Mem.volatile_read_u32(Ffi.ptr_add(mapped.p_data, 48 * rp + 512))
    res.grad_g = Mem.volatile_read_u32(Ffi.ptr_add(mapped.p_data, 210 * rp + 800))
    res.grad_b = Mem.volatile_read_u32(Ffi.ptr_add(mapped.p_data, 210 * rp + 224))
    res.grad_c = Mem.volatile_read_u32(Ffi.ptr_add(mapped.p_data, 162 * rp + 512))
    res.draw_rgba = res.grad_c
    res.grad_ok = val.gradient_samples_valid?(res.grad_r, res.grad_g, res.grad_b, res.grad_c)
    Ffi.call_system[Void](wc.com_vtable_fn(ctx, 15), ctx, stg_tex, 0_u32)
    res.stage_ok = 1_u32
  else
    res.last_hr = hr_m.to_u32
  end

  wc.com_release(vb)
  wc.com_release(stg_tex)
  wc.com_release(rtv)
  wc.com_release(rt_tex)
  res
end

trusted def run_d3d11_suite -> D3d11RunState
  mut st = D3d11RunState.new(
    pass: false, vendor_id: 0_u32, device_id: 0_u32, feature_level: 0_u32,
    clear_rgba: 0_u32, draw_rgba: 0_u32, grad_r: 0_u32, grad_g: 0_u32, grad_b: 0_u32, grad_c: 0_u32,
    grad_ok: false, present_hr: 0xFFFF_FFFF_u32, last_hr: 0_u32, stage_ok: 0_u32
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
  st.feature_level = out_fl

  # Query IDXGIDevice -> IDXGIAdapter -> GetDesc + IDXGIFactory1
  mut dxgi_dev: RawPtr = Ffi.null
  mut iid_dev = wabi.iid_idxgi_device()
  hr_qi = Ffi.call_system[Int32](wc.com_vtable_fn(dev, 0), dev, Mem.addr_of(iid_dev), Mem.addr_of(dxgi_dev))
  mut adapter: RawPtr = Ffi.null
  mut factory: RawPtr = Ffi.null
  if hr_qi >= 0_i32 && !Ffi.null?(dxgi_dev)
    _ = Ffi.call_system[Int32](wc.com_vtable_fn(dxgi_dev, 7), dxgi_dev, Mem.addr_of(adapter))
    if !Ffi.null?(adapter)
      mut desc = wabi.DxgiAdapterDesc.new(
        description: FixedArray.filled(0_u16), vendor_id: 0_u32, device_id: 0_u32, sub_sys_id: 0_u32, revision: 0_u32,
        dedicated_video_memory: Ffi.null, dedicated_system_memory: Ffi.null, shared_system_memory: Ffi.null,
        adapter_luid: wabi.WinLuid.new(low_part: 0_u32, high_part: 0_i32)
      )
      if Ffi.call_system[Int32](wc.com_vtable_fn(adapter, 8), adapter, Mem.addr_of(desc)) >= 0_i32
        st.vendor_id = desc.vendor_id
        st.device_id = desc.device_id
      end
      mut iid_fac = wabi.iid_idxgi_factory1()
      _ = Ffi.call_system[Int32](wc.com_vtable_fn(adapter, 6), adapter, Mem.addr_of(iid_fac), Mem.addr_of(factory))
    end
  end

  # RenderTarget + Dynamic VB + HLSL Draw + Staging Readback
  st = draw_and_readback_d3d11!(dev, ctx, st)

  # DXGI SwapChain Present on hidden Win32 HWND
  hwnd = wc.create_hidden_window("HeliosD3d11TestWnd", 256_i32, 256_i32)
  mut sc: RawPtr = Ffi.null
  if !Ffi.null?(factory) && !Ffi.null?(hwnd)
    mut sc_desc = wabi.DxgiSwapChainDesc.new(
      buffer_desc: wabi.DxgiModeDesc.new(
        width: 256_u32, height: 256_u32,
        refresh_rate: wabi.DxgiRational.new(numerator: 60_u32, denominator: 1_u32),
        format: 28_u32, scanline_ordering: 0_u32, scaling: 0_u32
      ),
      sample_desc: wabi.DxgiSampleDesc.new(count: 1_u32, quality: 0_u32),
      buffer_usage: 0x20_u32, buffer_count: 2_u32, output_window: hwnd,
      windowed: 1_i32, swap_effect: 0_u32, flags: 0_u32
    )
    hr_sc = Ffi.call_system[Int32](wc.com_vtable_fn(factory, 10), factory, dev, Mem.addr_of(sc_desc), Mem.addr_of(sc))
    if hr_sc >= 0_i32 && !Ffi.null?(sc)
      st.present_hr = Ffi.call_system[Int32](wc.com_vtable_fn(sc, 8), sc, 0_u32, 0_u32).to_u32
    else
      st.present_hr = hr_sc.to_u32
    end
  end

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
    val.d3d11_feature_level_ok?(st.feature_level) &&
    st.stage_ok == 1_u32 &&
    val.rgba_pixel_matches?(st.clear_rgba, val.D3D11_CLEAR_RGBA, val.RGBA_CHANNEL_TOLERANCE) &&
    st.grad_ok &&
    st.present_hr == 0_u32
  st
end

#[export("mainCRTStartup", cc: "c")]
pub def main_crt_startup
  trusted(reason: "freestanding Windows console test entrypoint") do
    st = run_d3d11_suite()
    mut jb = val.JsonBuf.create()
    jb.push_str!("{\"test\":\"d3d11\",\"arch\":")
    jb.push_json_quoted!(wc.arch_str())
    jb.push_str!(",\"pass\":")
    jb.push_bool!(st.pass)
    jb.push_str!(",\"vendor_id\":")
    jb.push_hex32_quoted!(st.vendor_id)
    jb.push_str!(",\"device_id\":")
    jb.push_hex32_quoted!(st.device_id)
    jb.push_str!(",\"feature_level\":")
    jb.push_hex32_quoted!(st.feature_level)
    jb.push_str!(",\"clear_rgba\":")
    jb.push_hex32_quoted!(st.clear_rgba)
    jb.push_str!(",\"draw_rgba\":")
    jb.push_hex32_quoted!(st.draw_rgba)
    jb.push_str!(",\"grad_r\":")
    jb.push_hex32_quoted!(st.grad_r)
    jb.push_str!(",\"grad_g\":")
    jb.push_hex32_quoted!(st.grad_g)
    jb.push_str!(",\"grad_b\":")
    jb.push_hex32_quoted!(st.grad_b)
    jb.push_str!(",\"grad_c\":")
    jb.push_hex32_quoted!(st.grad_c)
    jb.push_str!(",\"grad_ok\":")
    jb.push_bool!(st.grad_ok)
    jb.push_str!(",\"present_hr\":")
    jb.push_hex32_quoted!(st.present_hr)
    jb.push_str!(",\"last_hr\":")
    jb.push_hex32_quoted!(st.last_hr)
    jb.push_byte!(125_u8)
    wc.exit_with_json(st.pass, Mem.addr_of(jb.data), jb.len.to_u32)
  end
end

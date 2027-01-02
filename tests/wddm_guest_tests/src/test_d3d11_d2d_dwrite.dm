# WDDM Guest Tests — Clean-Room D3D11 + Direct2D + DirectWrite Conformance Suite (Helios vs WARP)
# Owns:    Side-by-side pixel-verified conformance of Helios HARDWARE (0x4859) against Windows WARP
#          covering D3D11 (Buffer<uint> R8_UINT SRV, split-component o#.x/y/z varyings, instanced
#          R16G16_SINT/R32_SINT VS inputs, Dynamic A8_UNORM MAP_WRITE_NOOVERWRITE readback,
#          4x MSAA ResolveSubresource, Dual-Source SRC1_COLOR blend), Direct2D (FillRectangle,
#          FillEllipse, DrawBitmap, FillOpacityMask A8), and DirectWrite (Grayscale, ClearType, Aliased).
# Flow:    Freestanding Win64/Win32 PE `.exe` emitting deterministic JSON and exit 0/1. Zero CRT.

module WddmGuestTestD3d11D2dDwrite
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

extern_spec("kernel32_mem", link: "kernel32", allocator: :none, cc: :system)
  def get_process_heap -> RawPtr as "GetProcessHeap"
  def heap_alloc(borrows h_heap: RawPtr, flags: UInt32, bytes: RawPtr) -> RawPtr as "HeapAlloc"
  def heap_free(borrows h_heap: RawPtr, flags: UInt32, borrows lp_mem: RawPtr) -> Int32 as "HeapFree"
  def qpc_now(borrows_mut lp_count: RawPtr) -> Int32 as "QueryPerformanceCounter"
  def qpc_freq(borrows_mut lp_freq: RawPtr) -> Int32 as "QueryPerformanceFrequency"
end

#[panic_handler]
def d2d_test_panic(_msg: StrView, _file: StrView, _line: Int32) -> Never
  _ = trusted(reason: "freestanding console exit on panic") do
    wc.kernel32.exit_process(2_u32)
    0_i32
  end
  while true
  end
end

const DXGI_FORMAT_B8G8R8A8_UNORM: UInt32 = 87_u32
const DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: UInt32 = 91_u32
const DXGI_FORMAT_D24_UNORM_S8_UINT: UInt32 = 45_u32
const DXGI_FORMAT_A8_UNORM: UInt32 = 65_u32
const DXGI_FORMAT_R8_UINT: UInt32 = 62_u32
const DXGI_FORMAT_R16G16_SINT: UInt32 = 38_u32
const DXGI_FORMAT_R32_SINT: UInt32 = 43_u32
const DXGI_FORMAT_R16_UINT: UInt32 = 57_u32
const D3D11_CREATE_DEVICE_BGRA_SUPPORT: UInt32 = 0x20_u32

struct GpuBackend
  dev: RawPtr
  ctx: RawPtr
  d2d_fac: RawPtr
  dw_fac: RawPtr
  dw_fmt: RawPtr
  vendor_id: UInt32
  feature_level: UInt32
  ok: Bool
end

struct ConfResults
  vendor_id: UInt32
  passed: UInt32
  total: UInt32
  mask: UInt32
  pass: Bool
end

trusted def alloc_zero(nbytes: Int64) -> RawPtr
  h = kernel32_mem.get_process_heap()
  return Ffi.null if Ffi.null?(h)
  kernel32_mem.heap_alloc(h, 0x0000_0008_u32, Ffi.ptr_add(Ffi.null, nbytes))
end

trusted def free_mem(p: RawPtr)
  return if Ffi.null?(p)
  h = kernel32_mem.get_process_heap()
  if !Ffi.null?(h)
    _ = kernel32_mem.heap_free(h, 0_u32, p)
  end
end

trusted def copy_sv_wstr!(dst: RawPtr, cap_chars: Int64, s: StrView)
  return if Ffi.null?(dst) || cap_chars <= 0
  mut i: Int64 = 0
  while i < s.len && i + 1 < cap_chars
    Mem.volatile_write_u16(Ffi.ptr_add(dst, i * 2), s.byte_at(i).to_u16)
    i += 1
  end
  Mem.volatile_write_u16(Ffi.ptr_add(dst, i * 2), 0_u16)
end

trusted def compile_hlsl(src: StrView, entry: StrView, target: StrView) -> RawPtr
  return Ffi.null if src.len <= 0 || src.len >= 1024
  p_src = alloc_zero(1024)
  return Ffi.null if Ffi.null?(p_src)
  mut entry_buf: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
  mut tgt_buf: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
  wc.copy_sv_cstr!(p_src, 1024, src)
  wc.copy_sv_cstr!(Mem.addr_of(entry_buf), 32, entry)
  wc.copy_sv_cstr!(Mem.addr_of(tgt_buf), 16, target)
  mut blob: RawPtr = Ffi.null
  mut err_blob: RawPtr = Ffi.null
  hr = d3dcompiler_47.d3d_compile(
    p_src, Ffi.ptr_add(Ffi.null, src.len), Ffi.null, Ffi.null, Ffi.null,
    Mem.addr_of(entry_buf), Mem.addr_of(tgt_buf), 0_u32, 0_u32,
    Mem.addr_of(blob), Mem.addr_of(err_blob)
  )
  free_mem(p_src)
  wc.com_release(err_blob)
  if hr < 0_i32
    wc.com_release(blob)
    Ffi.null
  else
    blob
  end
end

trusted def init_backend(driver_type: UInt32) -> GpuBackend
  mut out = GpuBackend.new(
    dev: Ffi.null, ctx: Ffi.null, d2d_fac: Ffi.null, dw_fac: Ffi.null, dw_fmt: Ffi.null,
    vendor_id: 0_u32, feature_level: 0_u32, ok: false
  )
  mut req_fls: FixedArray[UInt32, 2] = FixedArray.filled(0_u32)
  req_fls[0] = val.D3D_FEATURE_LEVEL_11_1
  req_fls[1] = val.D3D_FEATURE_LEVEL_11_0
  mut dev: RawPtr = Ffi.null
  mut ctx: RawPtr = Ffi.null
  mut fl: UInt32 = 0_u32
  hr = d3d11.d3d11_create_device(
    Ffi.null, driver_type, Ffi.null, D3D11_CREATE_DEVICE_BGRA_SUPPORT,
    Mem.addr_of(req_fls), 2_u32, 7_u32, Mem.addr_of(dev), Mem.addr_of(fl), Mem.addr_of(ctx)
  )
  return out if hr < 0_i32 || Ffi.null?(dev) || Ffi.null?(ctx)
  out.dev = dev
  out.ctx = ctx
  out.feature_level = fl

  # Query Adapter VendorId
  mut dxgi_dev: RawPtr = Ffi.null
  mut iid_dev = wabi.iid_idxgi_device()
  if Ffi.call_system[Int32](wc.com_vtable_fn(dev, 0), dev, Mem.addr_of(iid_dev), Mem.addr_of(dxgi_dev)) >= 0_i32 && !Ffi.null?(dxgi_dev)
    mut adp: RawPtr = Ffi.null
    if Ffi.call_system[Int32](wc.com_vtable_fn(dxgi_dev, 7), dxgi_dev, Mem.addr_of(adp)) >= 0_i32 && !Ffi.null?(adp)
      mut desc = wabi.DxgiAdapterDesc.new(
        description: FixedArray.filled(0_u16), vendor_id: 0_u32, device_id: 0_u32, sub_sys_id: 0_u32, revision: 0_u32,
        dedicated_video_memory: Ffi.null, dedicated_system_memory: Ffi.null, shared_system_memory: Ffi.null,
        adapter_luid: wabi.WinLuid.new(low_part: 0_u32, high_part: 0_i32)
      )
      if Ffi.call_system[Int32](wc.com_vtable_fn(adp, 8), adp, Mem.addr_of(desc)) >= 0_i32
        out.vendor_id = desc.vendor_id
      end
      wc.com_release(adp)
    end
    wc.com_release(dxgi_dev)
  end

  # Dynamically load d2d1.dll & dwrite.dll (zero MinGW import-lib dependencies, works on x64 & WoW64 x86)
  mut n_d2d: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
  mut f_d2d: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
  wc.copy_sv_cstr!(Mem.addr_of(n_d2d), 16, "d2d1.dll")
  wc.copy_sv_cstr!(Mem.addr_of(f_d2d), 32, "D2D1CreateFactory")
  h_d2d = wc.kernel32.load_library_a(Mem.addr_of(n_d2d))
  if !Ffi.null?(h_d2d)
    pfn_d2d = wc.kernel32.get_proc_address(h_d2d, Mem.addr_of(f_d2d))
    if !Ffi.null?(pfn_d2d)
      mut iid_d2d = wabi.iid_id2d1_factory()
      mut fac: RawPtr = Ffi.null
      if Ffi.call_system[Int32](pfn_d2d, 0_u32, Mem.addr_of(iid_d2d), Ffi.null, Mem.addr_of(fac)) >= 0_i32
        out.d2d_fac = fac
      end
    end
  end

  mut n_dw: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
  mut f_dw: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
  wc.copy_sv_cstr!(Mem.addr_of(n_dw), 16, "dwrite.dll")
  wc.copy_sv_cstr!(Mem.addr_of(f_dw), 32, "DWriteCreateFactory")
  h_dw = wc.kernel32.load_library_a(Mem.addr_of(n_dw))
  if !Ffi.null?(h_dw)
    pfn_dw = wc.kernel32.get_proc_address(h_dw, Mem.addr_of(f_dw))
    if !Ffi.null?(pfn_dw)
      mut iid_dw = wabi.iid_idwrite_factory()
      mut dwf: RawPtr = Ffi.null
      if Ffi.call_system[Int32](pfn_dw, 0_u32, Mem.addr_of(iid_dw), Mem.addr_of(dwf)) >= 0_i32 && !Ffi.null?(dwf)
        out.dw_fac = dwf
        mut w_font: FixedArray[UInt16, 16] = FixedArray.filled(0_u16)
        mut w_loc: FixedArray[UInt16, 16] = FixedArray.filled(0_u16)
        copy_sv_wstr!(Mem.addr_of(w_font), 16, "Segoe UI")
        copy_sv_wstr!(Mem.addr_of(w_loc), 16, "en-us")
        mut tf: RawPtr = Ffi.null
        # IDWriteFactory::CreateTextFormat (vtable slot 15)
        if Ffi.call_system[Int32](
          wc.com_vtable_fn(dwf, 15), dwf, Mem.addr_of(w_font), Ffi.null,
          400_u32, 0_u32, 5_u32, 20.0_f32, Mem.addr_of(w_loc), Mem.addr_of(tf)
        ) >= 0_i32
          out.dw_fmt = tf
        end
      end
    end
  end

  out.ok = !Ffi.null?(out.dev) && !Ffi.null?(out.ctx) && !Ffi.null?(out.d2d_fac) && !Ffi.null?(out.dw_fmt)
  out
end

trusted def destroy_backend!(b: GpuBackend)
  wc.com_release(b.dw_fmt)
  wc.com_release(b.dw_fac)
  wc.com_release(b.d2d_fac)
  wc.com_release(b.ctx)
  wc.com_release(b.dev)
end

trusted def create_rt_tex(dev: RawPtr, w: UInt32, h: UInt32, samples: UInt32) -> RawPtr
  mut desc = wabi.D3d11Texture2dDesc.new(
    width: w, height: h, mip_levels: 1_u32, array_size: 1_u32,
    format: DXGI_FORMAT_B8G8R8A8_UNORM,
    sample_desc: wabi.DxgiSampleDesc.new(count: samples, quality: 0_u32),
    usage: 0_u32, bind_flags: if samples > 1_u32 then 0x20_u32 else 0x28_u32 end,
    cpu_access_flags: 0_u32, misc_flags: 0_u32
  )
  mut tex: RawPtr = Ffi.null
  _ = Ffi.call_system[Int32](wc.com_vtable_fn(dev, 5), dev, Mem.addr_of(desc), Ffi.null, Mem.addr_of(tex))
  tex
end

trusted def readback_tex_bgra!(dev: RawPtr, ctx: RawPtr, src_tex: RawPtr, w: UInt32, h: UInt32, out_px: RawPtr) -> Bool
  return false if Ffi.null?(src_tex) || Ffi.null?(out_px)
  mut stg_d = wabi.D3d11Texture2dDesc.new(
    width: w, height: h, mip_levels: 1_u32, array_size: 1_u32,
    format: DXGI_FORMAT_B8G8R8A8_UNORM,
    sample_desc: wabi.DxgiSampleDesc.new(count: 1_u32, quality: 0_u32),
    usage: 3_u32, bind_flags: 0_u32, cpu_access_flags: 0x20000_u32, misc_flags: 0_u32
  )
  mut stg: RawPtr = Ffi.null
  hr = Ffi.call_system[Int32](wc.com_vtable_fn(dev, 5), dev, Mem.addr_of(stg_d), Ffi.null, Mem.addr_of(stg))
  return false if hr < 0_i32 || Ffi.null?(stg)
  Ffi.call_system[Void](wc.com_vtable_fn(ctx, 47), ctx, stg, src_tex)
  mut mapped = wabi.D3d11MappedSubresource.new(p_data: Ffi.null, row_pitch: 0_u32, depth_pitch: 0_u32)
  hr_m = Ffi.call_system[Int32](wc.com_vtable_fn(ctx, 14), ctx, stg, 0_u32, 1_u32, 0_u32, Mem.addr_of(mapped))
  mut ok = false
  if hr_m >= 0_i32 && !Ffi.null?(mapped.p_data)
    rp = mapped.row_pitch.to_i64
    mut y: UInt32 = 0_u32
    while y < h
      mut x: UInt32 = 0_u32
      while x < w
        px = Mem.volatile_read_u32(Ffi.ptr_add(mapped.p_data, y.to_i64 * rp + x.to_i64 * 4))
        Mem.volatile_write_u32(Ffi.ptr_add(out_px, (y.to_i64 * w.to_i64 + x.to_i64) * 4), px)
        x += 1_u32
      end
      y += 1_u32
    end
    Ffi.call_system[Void](wc.com_vtable_fn(ctx, 15), ctx, stg, 0_u32)
    ok = true
  end
  wc.com_release(stg)
  ok
end

trusted def bind_fullscreen_rt!(ctx: RawPtr, rtv: RawPtr, w: UInt32, h: UInt32, clr_r: Float32, clr_g: Float32, clr_b: Float32)
  mut clr = wabi.D2d1Vec4F.new(a: clr_r, b: clr_g, c: clr_b, d: 1.0_f32)
  Ffi.call_system[Void](wc.com_vtable_fn(ctx, 50), ctx, rtv, Mem.addr_of(clr))
  mut rtv_s: RawPtr = rtv
  mut vp = wabi.D3d11Viewport.new(
    top_left_x: 0.0_f32, top_left_y: 0.0_f32, width: w.to_f32, height: h.to_f32,
    min_depth: 0.0_f32, max_depth: 1.0_f32
  )
  Ffi.call_system[Void](wc.com_vtable_fn(ctx, 33), ctx, 1_u32, Mem.addr_of(rtv_s), Ffi.null)
  Ffi.call_system[Void](wc.com_vtable_fn(ctx, 44), ctx, 1_u32, Mem.addr_of(vp))
  Ffi.call_system[Void](wc.com_vtable_fn(ctx, 35), ctx, Ffi.null, Ffi.null, 0xFFFF_FFFF_u32)
  Ffi.call_system[Void](wc.com_vtable_fn(ctx, 17), ctx, Ffi.null)
  Ffi.call_system[Void](wc.com_vtable_fn(ctx, 24), ctx, 4_u32)
end

trusted def compare_surfaces(
  h_px: RawPtr, w_px: RawPtr, total_px: UInt32, bg_px: UInt32,
  ch_tol: UInt32, min_lit: UInt32, max_mismatch: UInt32
) -> Bool
  mut lit_h: UInt32 = 0_u32
  mut lit_w: UInt32 = 0_u32
  mut bad: UInt32 = 0_u32
  mut i: UInt32 = 0_u32
  while i < total_px
    hp = Mem.volatile_read_u32(Ffi.ptr_add(h_px, i.to_i64 * 4))
    wp = Mem.volatile_read_u32(Ffi.ptr_add(w_px, i.to_i64 * 4))
    if !val.rgba_pixel_matches?(hp, bg_px, 4_u32) then lit_h += 1_u32 end
    if !val.rgba_pixel_matches?(wp, bg_px, 4_u32) then lit_w += 1_u32 end
    if !val.rgba_pixel_matches?(hp, wp, ch_tol) then bad += 1_u32 end
    i += 1_u32
  end
  val.conformance_surface_matches?(lit_h, lit_w, min_lit, bad, max_mismatch)
end

# ---- Test 1 (Bug E1): Buffer<uint> DXGI_FORMAT_R8_UINT Texel Buffer SRV ----
trusted def run_d3d_buf_r8_uint(b: GpuBackend, out_px: RawPtr) -> Bool
  rt = create_rt_tex(b.dev, 64_u32, 64_u32, 1_u32)
  return false if Ffi.null?(rt)
  mut rtv: RawPtr = Ffi.null
  _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 9), b.dev, rt, Ffi.null, Mem.addr_of(rtv))
  mut bd = wabi.D3d11BufferDesc.new(byte_width: 4096_u32, usage: 2_u32, bind_flags: 8_u32, cpu_access_flags: 0x10000_u32, misc_flags: 0_u32, structure_byte_stride: 0_u32)
  mut buf: RawPtr = Ffi.null
  _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 3), b.dev, Mem.addr_of(bd), Ffi.null, Mem.addr_of(buf))
  mut ok = false
  if !Ffi.null?(rtv) && !Ffi.null?(buf)
    mut mapped = wabi.D3d11MappedSubresource.new(p_data: Ffi.null, row_pitch: 0_u32, depth_pitch: 0_u32)
    if Ffi.call_system[Int32](wc.com_vtable_fn(b.ctx, 14), b.ctx, buf, 0_u32, 4_u32, 0_u32, Mem.addr_of(mapped)) >= 0_i32 && !Ffi.null?(mapped.p_data)
      mut i: Int64 = 0
      while i < 4096
        Mem.volatile_write_u8(Ffi.ptr_add(mapped.p_data, i), (i & 255).to_u8)
        i += 1
      end
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 15), b.ctx, buf, 0_u32)
    end
    mut sd = wabi.D3d11SrvDesc.new(format: DXGI_FORMAT_R8_UINT, view_dimension: 1_u32, u0: 0_u32, u1: 4096_u32, u2: 0_u32, u3: 0_u32)
    mut srv: RawPtr = Ffi.null
    _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 7), b.dev, buf, Mem.addr_of(sd), Mem.addr_of(srv))
    vsb = compile_hlsl("float4 VS(uint id:SV_VertexID):SV_Position{float2 p=float2((id==1)?3.0:-1.0,(id==2)?-3.0:1.0);return float4(p,0,1);}", "VS", "vs_4_0")
    psb = compile_hlsl("Buffer<uint> t0:register(t0);float4 PS(float4 p:SV_Position):SV_Target{uint v=t0.Load(200);return float4(v/255.0,0.5,0.25,1.0);}", "PS", "ps_4_0")
    mut vs: RawPtr = Ffi.null
    mut ps: RawPtr = Ffi.null
    if !Ffi.null?(srv) && !Ffi.null?(vsb) && !Ffi.null?(psb)
      _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 12), b.dev, Ffi.call_system[RawPtr](wc.com_vtable_fn(vsb, 3), vsb), Ffi.call_system[RawPtr](wc.com_vtable_fn(vsb, 4), vsb), Ffi.null, Mem.addr_of(vs))
      _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 15), b.dev, Ffi.call_system[RawPtr](wc.com_vtable_fn(psb, 3), psb), Ffi.call_system[RawPtr](wc.com_vtable_fn(psb, 4), psb), Ffi.null, Mem.addr_of(ps))
      if !Ffi.null?(vs) && !Ffi.null?(ps)
        bind_fullscreen_rt!(b.ctx, rtv, 64_u32, 64_u32, 0.0_f32, 0.0_f32, 0.0_f32)
        mut srv_s: RawPtr = srv
        Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 11), b.ctx, vs, Ffi.null, 0_u32)
        Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 9), b.ctx, ps, Ffi.null, 0_u32)
        Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 8), b.ctx, 0_u32, 1_u32, Mem.addr_of(srv_s))
        Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 13), b.ctx, 3_u32, 0_u32)
        mut null_s: RawPtr = Ffi.null
        Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 8), b.ctx, 0_u32, 1_u32, Mem.addr_of(null_s))
        ok = readback_tex_bgra!(b.dev, b.ctx, rt, 64_u32, 64_u32, out_px)
      end
    end
    wc.com_release(ps); wc.com_release(vs); wc.com_release(psb); wc.com_release(vsb); wc.com_release(srv)
  end
  wc.com_release(buf); wc.com_release(rtv); wc.com_release(rt)
  ok
end

# ---- Test 2 (Bug E2): Split-Component Inter-Stage Varyings (o1.x, o1.y, o1.z SINT32) ----
trusted def run_d3d_split_comp(b: GpuBackend, out_px: RawPtr) -> Bool
  rt = create_rt_tex(b.dev, 64_u32, 64_u32, 1_u32)
  return false if Ffi.null?(rt)
  mut rtv: RawPtr = Ffi.null
  _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 9), b.dev, rt, Ffi.null, Mem.addr_of(rtv))
  src: StrView = "struct VO{float4 p:SV_Position;nointerpolation int a:A0;nointerpolation int b:B0;nointerpolation int c:C0;};VO VS(uint id:SV_VertexID){VO o;o.p=float4((id==1)?3.0:-1.0,(id==2)?-3.0:1.0,0,1);o.a=200;o.b=128;o.c=64;return o;}float4 PS(VO i):SV_Target{return float4(i.a/255.0,i.b/255.0,i.c/255.0,1.0);}"
  vsb = compile_hlsl(src, "VS", "vs_4_0")
  psb = compile_hlsl(src, "PS", "ps_4_0")
  mut vs: RawPtr = Ffi.null
  mut ps: RawPtr = Ffi.null
  mut ok = false
  if !Ffi.null?(rtv) && !Ffi.null?(vsb) && !Ffi.null?(psb)
    _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 12), b.dev, Ffi.call_system[RawPtr](wc.com_vtable_fn(vsb, 3), vsb), Ffi.call_system[RawPtr](wc.com_vtable_fn(vsb, 4), vsb), Ffi.null, Mem.addr_of(vs))
    _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 15), b.dev, Ffi.call_system[RawPtr](wc.com_vtable_fn(psb, 3), psb), Ffi.call_system[RawPtr](wc.com_vtable_fn(psb, 4), psb), Ffi.null, Mem.addr_of(ps))
    if !Ffi.null?(vs) && !Ffi.null?(ps)
      bind_fullscreen_rt!(b.ctx, rtv, 64_u32, 64_u32, 0.0_f32, 0.0_f32, 0.0_f32)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 11), b.ctx, vs, Ffi.null, 0_u32)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 9), b.ctx, ps, Ffi.null, 0_u32)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 13), b.ctx, 3_u32, 0_u32)
      ok = readback_tex_bgra!(b.dev, b.ctx, rt, 64_u32, 64_u32, out_px)
    end
  end
  wc.com_release(ps); wc.com_release(vs); wc.com_release(psb); wc.com_release(vsb); wc.com_release(rtv); wc.com_release(rt)
  ok
end

# ---- Test 3 (Bug D1): Instanced R16G16_SINT + R32_SINT Vertex Inputs ----
trusted def run_d3d_int_instanced(b: GpuBackend, out_px: RawPtr) -> Bool
  rt = create_rt_tex(b.dev, 64_u32, 64_u32, 1_u32)
  return false if Ffi.null?(rt)
  mut rtv: RawPtr = Ffi.null
  _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 9), b.dev, rt, Ffi.null, Mem.addr_of(rtv))
  src: StrView = "struct VI{int2 p:POSITION;int c:TEXCOORD0;};struct VO{float4 p:SV_Position;float4 col:COLOR;};VO VS(VI i){VO o;o.p=float4(i.p.x/32.0-1.0,1.0-i.p.y/32.0,0,1);o.col=float4(i.c/255.0,0.5,0.25,1.0);return o;}float4 PS(VO i):SV_Target{return i.col;}"
  vsb = compile_hlsl(src, "VS", "vs_4_0")
  psb = compile_hlsl(src, "PS", "ps_4_0")
  mut vs: RawPtr = Ffi.null; mut ps: RawPtr = Ffi.null; mut il: RawPtr = Ffi.null
  mut vb0: RawPtr = Ffi.null; mut vb1: RawPtr = Ffi.null; mut ib: RawPtr = Ffi.null
  mut ok = false
  if !Ffi.null?(rtv) && !Ffi.null?(vsb) && !Ffi.null?(psb)
    vp = Ffi.call_system[RawPtr](wc.com_vtable_fn(vsb, 3), vsb)
    vsz = Ffi.call_system[RawPtr](wc.com_vtable_fn(vsb, 4), vsb)
    _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 12), b.dev, vp, vsz, Ffi.null, Mem.addr_of(vs))
    _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 15), b.dev, Ffi.call_system[RawPtr](wc.com_vtable_fn(psb, 3), psb), Ffi.call_system[RawPtr](wc.com_vtable_fn(psb, 4), psb), Ffi.null, Mem.addr_of(ps))
    mut s0: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
    mut s1: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
    wc.copy_sv_cstr!(Mem.addr_of(s0), 16, "POSITION")
    wc.copy_sv_cstr!(Mem.addr_of(s1), 16, "TEXCOORD")
    e0 = wabi.D3d11InputElementDesc.new(semantic_name: Mem.addr_of(s0), semantic_index: 0_u32, format: DXGI_FORMAT_R16G16_SINT, input_slot: 0_u32, aligned_byte_offset: 0_u32, input_slot_class: 0_u32, instance_data_step_rate: 0_u32)
    mut els: FixedArray[wabi.D3d11InputElementDesc, 2] = FixedArray.filled(e0)
    els[1] = wabi.D3d11InputElementDesc.new(semantic_name: Mem.addr_of(s1), semantic_index: 0_u32, format: DXGI_FORMAT_R32_SINT, input_slot: 1_u32, aligned_byte_offset: 0_u32, input_slot_class: 1_u32, instance_data_step_rate: 1_u32)
    _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 11), b.dev, Mem.addr_of(els), 2_u32, vp, vsz, Mem.addr_of(il))
    mut b0d = wabi.D3d11BufferDesc.new(byte_width: 16_u32, usage: 2_u32, bind_flags: 1_u32, cpu_access_flags: 0x10000_u32, misc_flags: 0_u32, structure_byte_stride: 0_u32)
    mut b1d = wabi.D3d11BufferDesc.new(byte_width: 16_u32, usage: 2_u32, bind_flags: 1_u32, cpu_access_flags: 0x10000_u32, misc_flags: 0_u32, structure_byte_stride: 0_u32)
    mut ibd = wabi.D3d11BufferDesc.new(byte_width: 16_u32, usage: 2_u32, bind_flags: 2_u32, cpu_access_flags: 0x10000_u32, misc_flags: 0_u32, structure_byte_stride: 0_u32)
    _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 3), b.dev, Mem.addr_of(b0d), Ffi.null, Mem.addr_of(vb0))
    _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 3), b.dev, Mem.addr_of(b1d), Ffi.null, Mem.addr_of(vb1))
    _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 3), b.dev, Mem.addr_of(ibd), Ffi.null, Mem.addr_of(ib))
    if !Ffi.null?(vs) && !Ffi.null?(ps) && !Ffi.null?(il) && !Ffi.null?(vb0) && !Ffi.null?(vb1) && !Ffi.null?(ib)
      mut m = wabi.D3d11MappedSubresource.new(p_data: Ffi.null, row_pitch: 0_u32, depth_pitch: 0_u32)
      if Ffi.call_system[Int32](wc.com_vtable_fn(b.ctx, 14), b.ctx, vb0, 0_u32, 4_u32, 0_u32, Mem.addr_of(m)) >= 0_i32 && !Ffi.null?(m.p_data)
        # Quad corners: (8,8), (56,8), (8,56), (56,56) as i16 pairs
        Mem.volatile_write_u16(Ffi.ptr_add(m.p_data, 0), 8_u16);  Mem.volatile_write_u16(Ffi.ptr_add(m.p_data, 2), 8_u16)
        Mem.volatile_write_u16(Ffi.ptr_add(m.p_data, 4), 56_u16); Mem.volatile_write_u16(Ffi.ptr_add(m.p_data, 6), 8_u16)
        Mem.volatile_write_u16(Ffi.ptr_add(m.p_data, 8), 8_u16);  Mem.volatile_write_u16(Ffi.ptr_add(m.p_data, 10), 56_u16)
        Mem.volatile_write_u16(Ffi.ptr_add(m.p_data, 12), 56_u16); Mem.volatile_write_u16(Ffi.ptr_add(m.p_data, 14), 56_u16)
        Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 15), b.ctx, vb0, 0_u32)
      end
      if Ffi.call_system[Int32](wc.com_vtable_fn(b.ctx, 14), b.ctx, vb1, 0_u32, 4_u32, 0_u32, Mem.addr_of(m)) >= 0_i32 && !Ffi.null?(m.p_data)
        Mem.volatile_write_u32(m.p_data, 210_u32)
        Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 15), b.ctx, vb1, 0_u32)
      end
      if Ffi.call_system[Int32](wc.com_vtable_fn(b.ctx, 14), b.ctx, ib, 0_u32, 4_u32, 0_u32, Mem.addr_of(m)) >= 0_i32 && !Ffi.null?(m.p_data)
        Mem.volatile_write_u16(Ffi.ptr_add(m.p_data, 0), 0_u16); Mem.volatile_write_u16(Ffi.ptr_add(m.p_data, 2), 1_u16); Mem.volatile_write_u16(Ffi.ptr_add(m.p_data, 4), 2_u16)
        Mem.volatile_write_u16(Ffi.ptr_add(m.p_data, 6), 2_u16); Mem.volatile_write_u16(Ffi.ptr_add(m.p_data, 8), 1_u16); Mem.volatile_write_u16(Ffi.ptr_add(m.p_data, 10), 3_u16)
        Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 15), b.ctx, ib, 0_u32)
      end
      bind_fullscreen_rt!(b.ctx, rtv, 64_u32, 64_u32, 0.0_f32, 0.0_f32, 0.0_f32)
      mut vbs: FixedArray[RawPtr, 2] = FixedArray.filled(Ffi.null)
      vbs[0] = vb0; vbs[1] = vb1
      mut strides: FixedArray[UInt32, 2] = FixedArray.filled(4_u32)
      mut offs: FixedArray[UInt32, 2] = FixedArray.filled(0_u32)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 17), b.ctx, il)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 18), b.ctx, 0_u32, 2_u32, Mem.addr_of(vbs), Mem.addr_of(strides), Mem.addr_of(offs))
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 19), b.ctx, ib, DXGI_FORMAT_R16_UINT, 0_u32)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 11), b.ctx, vs, Ffi.null, 0_u32)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 9), b.ctx, ps, Ffi.null, 0_u32)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 20), b.ctx, 6_u32, 1_u32, 0_u32, 0_i32, 0_u32)
      ok = readback_tex_bgra!(b.dev, b.ctx, rt, 64_u32, 64_u32, out_px)
    end
  end
  wc.com_release(ib); wc.com_release(vb1); wc.com_release(vb0); wc.com_release(il)
  wc.com_release(ps); wc.com_release(vs); wc.com_release(psb); wc.com_release(vsb); wc.com_release(rtv); wc.com_release(rt)
  ok
end

# ---- Test 4 (A8 Swizzle + Partial UpdateSubresource pDstBox): DEFAULT A8_UNORM + Sub-Rect Upload ----
trusted def run_d3d_a8_dynamic(b: GpuBackend, out_px: RawPtr) -> Bool
  rt = create_rt_tex(b.dev, 64_u32, 64_u32, 1_u32)
  return false if Ffi.null?(rt)
  mut rtv: RawPtr = Ffi.null
  _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 9), b.dev, rt, Ffi.null, Mem.addr_of(rtv))
  mut a8d = wabi.D3d11Texture2dDesc.new(
    width: 64_u32, height: 64_u32, mip_levels: 1_u32, array_size: 1_u32,
    format: DXGI_FORMAT_A8_UNORM, sample_desc: wabi.DxgiSampleDesc.new(count: 1_u32, quality: 0_u32),
    usage: 0_u32, bind_flags: 8_u32, cpu_access_flags: 0_u32, misc_flags: 0_u32
  )
  mut a8t: RawPtr = Ffi.null
  _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 5), b.dev, Mem.addr_of(a8d), Ffi.null, Mem.addr_of(a8t))
  mut ok = false
  if !Ffi.null?(rtv) && !Ffi.null?(a8t)
    # Legal D3D11 sub-rect UpdateSubresource (ID3D11DeviceContext::UpdateSubresource = vtable slot 48):
    # Pass 1: upload full 64x64 with left=200, right=50; Pass 2: overwrite right half [32..64] with 120 via pDstBox!
    up_full = alloc_zero(4096)
    up_half = alloc_zero(2048)
    if !Ffi.null?(up_full) && !Ffi.null?(up_half)
      mut y: Int64 = 0
      while y < 64
        mut x: Int64 = 0
        while x < 64
          Mem.volatile_write_u8(Ffi.ptr_add(up_full, y * 64 + x), if x < 32 then 200_u8 else 50_u8 end)
          x += 1
        end
        mut hx: Int64 = 0
        while hx < 32
          Mem.volatile_write_u8(Ffi.ptr_add(up_half, y * 32 + hx), 120_u8)
          hx += 1
        end
        y += 1
      end
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 48), b.ctx, a8t, 0_u32, Ffi.null, up_full, 64_u32, 4096_u32)
      mut bx = wabi.D3d11Box.new(left: 32_u32, top: 0_u32, front: 0_u32, right: 64_u32, bottom: 64_u32, back: 1_u32)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 48), b.ctx, a8t, 0_u32, Mem.addr_of(bx), up_half, 32_u32, 2048_u32)
    end
    free_mem(up_half); free_mem(up_full)
    mut srv: RawPtr = Ffi.null
    _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 7), b.dev, a8t, Ffi.null, Mem.addr_of(srv))
    mut sd = wabi.D3d11SamplerDesc.new(filter: 0_u32, addr_u: 3_u32, addr_v: 3_u32, addr_w: 3_u32, mip_lod_bias: 0.0_f32, max_anisotropy: 1_u32, comparison_func: 1_u32, border_r: 0.0_f32, border_g: 0.0_f32, border_b: 0.0_f32, border_a: 0.0_f32, min_lod: 0.0_f32, max_lod: 0.0_f32)
    mut ss: RawPtr = Ffi.null
    _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 23), b.dev, Mem.addr_of(sd), Mem.addr_of(ss))
    vsb = compile_hlsl("struct VO{float4 p:SV_Position;float2 uv:TEXCOORD0;};VO VS(uint id:SV_VertexID){VO o;float2 p=float2((id==1)?3.0:-1.0,(id==2)?-3.0:1.0);o.p=float4(p,0,1);o.uv=float2(p.x*0.5+0.5,0.5-p.y*0.5);return o;}", "VS", "vs_4_0")
    psb = compile_hlsl("Texture2D t0:register(t0);SamplerState s0:register(s0);float4 PS(float4 p:SV_Position,float2 uv:TEXCOORD0):SV_Target{float a=t0.Sample(s0,uv).a;return float4(a,a,a,1.0);}", "PS", "ps_4_0")
    mut vs: RawPtr = Ffi.null; mut ps: RawPtr = Ffi.null
    if !Ffi.null?(srv) && !Ffi.null?(ss) && !Ffi.null?(vsb) && !Ffi.null?(psb)
      _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 12), b.dev, Ffi.call_system[RawPtr](wc.com_vtable_fn(vsb, 3), vsb), Ffi.call_system[RawPtr](wc.com_vtable_fn(vsb, 4), vsb), Ffi.null, Mem.addr_of(vs))
      _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 15), b.dev, Ffi.call_system[RawPtr](wc.com_vtable_fn(psb, 3), psb), Ffi.call_system[RawPtr](wc.com_vtable_fn(psb, 4), psb), Ffi.null, Mem.addr_of(ps))
      if !Ffi.null?(vs) && !Ffi.null?(ps)
        bind_fullscreen_rt!(b.ctx, rtv, 64_u32, 64_u32, 0.0_f32, 0.0_f32, 0.0_f32)
        mut srv_s: RawPtr = srv; mut ss_s: RawPtr = ss
        Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 11), b.ctx, vs, Ffi.null, 0_u32)
        Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 9), b.ctx, ps, Ffi.null, 0_u32)
        Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 8), b.ctx, 0_u32, 1_u32, Mem.addr_of(srv_s))
        Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 10), b.ctx, 0_u32, 1_u32, Mem.addr_of(ss_s))
        Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 13), b.ctx, 3_u32, 0_u32)
        mut null_s: RawPtr = Ffi.null
        Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 8), b.ctx, 0_u32, 1_u32, Mem.addr_of(null_s))
        ok = readback_tex_bgra!(b.dev, b.ctx, rt, 64_u32, 64_u32, out_px)
      end
    end
    wc.com_release(ps); wc.com_release(vs); wc.com_release(psb); wc.com_release(vsb); wc.com_release(ss); wc.com_release(srv)
  end
  wc.com_release(a8t); wc.com_release(rtv); wc.com_release(rt)
  ok
end

# ---- Test 5 (Bug C1): 4x MSAA Render + ResolveSubresource ----
trusted def run_d3d_msaa4x(b: GpuBackend, out_px: RawPtr) -> Bool
  rt_ms = create_rt_tex(b.dev, 64_u32, 64_u32, 4_u32)
  rt_1x = create_rt_tex(b.dev, 64_u32, 64_u32, 1_u32)
  return false if Ffi.null?(rt_ms) || Ffi.null?(rt_1x)
  mut rtv: RawPtr = Ffi.null
  _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 9), b.dev, rt_ms, Ffi.null, Mem.addr_of(rtv))
  vsb = compile_hlsl("float4 VS(uint id:SV_VertexID):SV_Position{float2 p=float2((id==1)?0.5:-0.5,(id==2)?-0.5:0.5);return float4(p,0,1);}", "VS", "vs_4_0")
  psb = compile_hlsl("float4 PS(float4 p:SV_Position):SV_Target{return float4(0.8,0.2,0.1,1.0);}", "PS", "ps_4_0")
  mut vs: RawPtr = Ffi.null; mut ps: RawPtr = Ffi.null
  mut ok = false
  if !Ffi.null?(rtv) && !Ffi.null?(vsb) && !Ffi.null?(psb)
    _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 12), b.dev, Ffi.call_system[RawPtr](wc.com_vtable_fn(vsb, 3), vsb), Ffi.call_system[RawPtr](wc.com_vtable_fn(vsb, 4), vsb), Ffi.null, Mem.addr_of(vs))
    _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 15), b.dev, Ffi.call_system[RawPtr](wc.com_vtable_fn(psb, 3), psb), Ffi.call_system[RawPtr](wc.com_vtable_fn(psb, 4), psb), Ffi.null, Mem.addr_of(ps))
    if !Ffi.null?(vs) && !Ffi.null?(ps)
      bind_fullscreen_rt!(b.ctx, rtv, 64_u32, 64_u32, 0.1_f32, 0.2_f32, 0.6_f32)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 11), b.ctx, vs, Ffi.null, 0_u32)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 9), b.ctx, ps, Ffi.null, 0_u32)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 13), b.ctx, 3_u32, 0_u32)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 57), b.ctx, rt_1x, 0_u32, rt_ms, 0_u32, DXGI_FORMAT_B8G8R8A8_UNORM)
      ok = readback_tex_bgra!(b.dev, b.ctx, rt_1x, 64_u32, 64_u32, out_px)
    end
  end
  wc.com_release(ps); wc.com_release(vs); wc.com_release(psb); wc.com_release(vsb); wc.com_release(rtv); wc.com_release(rt_1x); wc.com_release(rt_ms)
  ok
end

# ---- Test 6: Dual-Source Blend (SRC1_COLOR / INV_SRC1_COLOR for ClearType!) ----
trusted def run_d3d_dual_src(b: GpuBackend, out_px: RawPtr) -> Bool
  rt = create_rt_tex(b.dev, 64_u32, 64_u32, 1_u32)
  return false if Ffi.null?(rt)
  mut rtv: RawPtr = Ffi.null
  _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 9), b.dev, rt, Ffi.null, Mem.addr_of(rtv))
  zrt = wabi.D3d11RtBlendDesc.new(blend_enable: 0_i32, src_blend: 2_u32, dest_blend: 1_u32, blend_op: 1_u32, src_blend_alpha: 2_u32, dest_blend_alpha: 1_u32, blend_op_alpha: 1_u32, render_target_write_mask: 15_u8, _p0: 0_u8, _p1: 0_u8, _p2: 0_u8)
  mut bdesc = wabi.D3d11BlendDesc.new(alpha_to_coverage_enable: 0_i32, independent_blend_enable: 0_i32, render_target: FixedArray.filled(zrt))
  # D3D11_BLEND_SRC1_COLOR=16, D3D11_BLEND_INV_SRC1_COLOR=17, D3D11_BLEND_ONE=2, D3D11_BLEND_INV_SRC1_ALPHA=19
  bdesc.render_target[0] = wabi.D3d11RtBlendDesc.new(blend_enable: 1_i32, src_blend: 16_u32, dest_blend: 17_u32, blend_op: 1_u32, src_blend_alpha: 2_u32, dest_blend_alpha: 19_u32, blend_op_alpha: 1_u32, render_target_write_mask: 15_u8, _p0: 0_u8, _p1: 0_u8, _p2: 0_u8)
  mut bs: RawPtr = Ffi.null
  _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 20), b.dev, Mem.addr_of(bdesc), Mem.addr_of(bs))
  vsb = compile_hlsl("float4 VS(uint id:SV_VertexID):SV_Position{float2 p=float2((id==1)?3.0:-1.0,(id==2)?-3.0:1.0);return float4(p,0,1);}", "VS", "vs_4_0")
  psb = compile_hlsl("struct PO{float4 c0:SV_Target0;float4 c1:SV_Target1;};PO PS(float4 p:SV_Position){PO o;o.c0=float4(1,1,1,1);o.c1=float4(0.8,0.5,0.2,1);return o;}", "PS", "ps_4_0")
  mut vs: RawPtr = Ffi.null; mut ps: RawPtr = Ffi.null
  mut ok = false
  if !Ffi.null?(rtv) && !Ffi.null?(bs) && !Ffi.null?(vsb) && !Ffi.null?(psb)
    _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 12), b.dev, Ffi.call_system[RawPtr](wc.com_vtable_fn(vsb, 3), vsb), Ffi.call_system[RawPtr](wc.com_vtable_fn(vsb, 4), vsb), Ffi.null, Mem.addr_of(vs))
    _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 15), b.dev, Ffi.call_system[RawPtr](wc.com_vtable_fn(psb, 3), psb), Ffi.call_system[RawPtr](wc.com_vtable_fn(psb, 4), psb), Ffi.null, Mem.addr_of(ps))
    if !Ffi.null?(vs) && !Ffi.null?(ps)
      bind_fullscreen_rt!(b.ctx, rtv, 64_u32, 64_u32, 0.2_f32, 0.2_f32, 0.2_f32)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 35), b.ctx, bs, Ffi.null, 0xFFFF_FFFF_u32)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 11), b.ctx, vs, Ffi.null, 0_u32)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 9), b.ctx, ps, Ffi.null, 0_u32)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 13), b.ctx, 3_u32, 0_u32)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 35), b.ctx, Ffi.null, Ffi.null, 0xFFFF_FFFF_u32)
      ok = readback_tex_bgra!(b.dev, b.ctx, rt, 64_u32, 64_u32, out_px)
    end
  end
  wc.com_release(ps); wc.com_release(vs); wc.com_release(psb); wc.com_release(vsb); wc.com_release(bs); wc.com_release(rtv); wc.com_release(rt)
  ok
end

# ---- Direct2D RenderTarget Helper ----
trusted def create_d2d_rt(b: GpuBackend, tex: RawPtr) -> RawPtr
  mut surf: RawPtr = Ffi.null
  mut iid_s = wabi.iid_idxgi_surface()
  hr_s = Ffi.call_system[Int32](wc.com_vtable_fn(tex, 0), tex, Mem.addr_of(iid_s), Mem.addr_of(surf))
  return Ffi.null if hr_s < 0_i32 || Ffi.null?(surf)
  mut rtp = wabi.D2d1RenderTargetProps.new(
    rt_type: 0_u32, dxgi_format: DXGI_FORMAT_B8G8R8A8_UNORM, alpha_mode: 1_u32,
    dpi_x: 96.0_f32, dpi_y: 96.0_f32, usage: 0_u32, min_level: 0_u32
  )
  mut d2d_rt: RawPtr = Ffi.null
  _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.d2d_fac, 15), b.d2d_fac, surf, Mem.addr_of(rtp), Mem.addr_of(d2d_rt))
  wc.com_release(surf)
  d2d_rt
end

# ---- Test 7: Direct2D Primitives (FillRectangle + Alpha + FillEllipse + DrawBitmap BGRA8) ----
trusted def run_d2d_primitives(b: GpuBackend, out_px: RawPtr) -> Bool
  rt_tex = create_rt_tex(b.dev, 64_u32, 64_u32, 1_u32)
  return false if Ffi.null?(rt_tex)
  d2d_rt = create_d2d_rt(b, rt_tex)
  mut ok = false
  if !Ffi.null?(d2d_rt)
    mut c_bg = wabi.D2d1Vec4F.new(a: 0.08_f32, b: 0.08_f32, c: 0.12_f32, d: 1.0_f32)
    mut c_red = wabi.D2d1Vec4F.new(a: 0.9_f32, b: 0.2_f32, c: 0.15_f32, d: 1.0_f32)
    mut c_grn = wabi.D2d1Vec4F.new(a: 0.1_f32, b: 0.85_f32, c: 0.25_f32, d: 0.5_f32)
    mut br_red: RawPtr = Ffi.null; mut br_grn: RawPtr = Ffi.null
    _ = Ffi.call_system[Int32](wc.com_vtable_fn(d2d_rt, 8), d2d_rt, Mem.addr_of(c_red), Ffi.null, Mem.addr_of(br_red))
    _ = Ffi.call_system[Int32](wc.com_vtable_fn(d2d_rt, 8), d2d_rt, Mem.addr_of(c_grn), Ffi.null, Mem.addr_of(br_grn))
    # 16x16 solid cyan BGRA8 bitmap
    bmp_src = alloc_zero(1024)
    mut bmp: RawPtr = Ffi.null
    if !Ffi.null?(bmp_src)
      mut i: Int64 = 0
      while i < 256
        Mem.volatile_write_u32(Ffi.ptr_add(bmp_src, i * 4), 0xFF00_E0F0_u32)
        i += 1
      end
      mut bp = wabi.D2d1BitmapProps.new(dxgi_format: DXGI_FORMAT_B8G8R8A8_UNORM, alpha_mode: 1_u32, dpi_x: 96.0_f32, dpi_y: 96.0_f32)
      sz_u64 = (16_u64 << 32_u64) | 16_u64
      _ = Ffi.call_system[Int32](wc.com_vtable_fn(d2d_rt, 4), d2d_rt, sz_u64, bmp_src, 64_u32, Mem.addr_of(bp), Mem.addr_of(bmp))
      free_mem(bmp_src)
    end
    if !Ffi.null?(br_red) && !Ffi.null?(br_grn)
      Ffi.call_system[Void](wc.com_vtable_fn(d2d_rt, 48), d2d_rt) # BeginDraw
      Ffi.call_system[Void](wc.com_vtable_fn(d2d_rt, 47), d2d_rt, Mem.addr_of(c_bg)) # Clear
      mut rc1 = wabi.D2d1Vec4F.new(a: 4.0_f32, b: 4.0_f32, c: 28.0_f32, d: 28.0_f32)
      Ffi.call_system[Void](wc.com_vtable_fn(d2d_rt, 17), d2d_rt, Mem.addr_of(rc1), br_red) # FillRectangle
      mut rc2 = wabi.D2d1Vec4F.new(a: 16.0_f32, b: 16.0_f32, c: 44.0_f32, d: 44.0_f32)
      Ffi.call_system[Void](wc.com_vtable_fn(d2d_rt, 17), d2d_rt, Mem.addr_of(rc2), br_grn) # Alpha50
      mut el = wabi.D2d1Vec4F.new(a: 46.0_f32, b: 46.0_f32, c: 12.0_f32, d: 12.0_f32)
      Ffi.call_system[Void](wc.com_vtable_fn(d2d_rt, 21), d2d_rt, Mem.addr_of(el), br_red) # FillEllipse
      if !Ffi.null?(bmp)
        mut drc = wabi.D2d1Vec4F.new(a: 42.0_f32, b: 4.0_f32, c: 58.0_f32, d: 20.0_f32)
        Ffi.call_system[Void](wc.com_vtable_fn(d2d_rt, 26), d2d_rt, bmp, Mem.addr_of(drc), 1.0_f32, 1_u32, Ffi.null)
      end
      if Ffi.call_system[Int32](wc.com_vtable_fn(d2d_rt, 49), d2d_rt, Ffi.null, Ffi.null) >= 0_i32
        ok = readback_tex_bgra!(b.dev, b.ctx, rt_tex, 64_u32, 64_u32, out_px)
      end
    end
    wc.com_release(bmp); wc.com_release(br_grn); wc.com_release(br_red); wc.com_release(d2d_rt)
  end
  wc.com_release(rt_tex)
  ok
end

# ---- Test 8: Direct2D FillOpacityMask (A8_UNORM STRAIGHT alpha) ----
trusted def run_d2d_opacity_mask(b: GpuBackend, out_px: RawPtr) -> Bool
  rt_tex = create_rt_tex(b.dev, 64_u32, 64_u32, 1_u32)
  return false if Ffi.null?(rt_tex)
  d2d_rt = create_d2d_rt(b, rt_tex)
  mut ok = false
  if !Ffi.null?(d2d_rt)
    mut c_bg = wabi.D2d1Vec4F.new(a: 0.05_f32, b: 0.05_f32, c: 0.08_f32, d: 1.0_f32)
    mut c_wh = wabi.D2d1Vec4F.new(a: 1.0_f32, b: 1.0_f32, c: 1.0_f32, d: 1.0_f32)
    mut br_wh: RawPtr = Ffi.null
    _ = Ffi.call_system[Int32](wc.com_vtable_fn(d2d_rt, 8), d2d_rt, Mem.addr_of(c_wh), Ffi.null, Mem.addr_of(br_wh))
    mask_src = alloc_zero(1024)
    mut mask_bmp: RawPtr = Ffi.null
    if !Ffi.null?(mask_src)
      mut i: Int64 = 0
      while i < 1024
        Mem.volatile_write_u8(Ffi.ptr_add(mask_src, i), 220_u8)
        i += 1
      end
      mut bp = wabi.D2d1BitmapProps.new(dxgi_format: DXGI_FORMAT_A8_UNORM, alpha_mode: 2_u32, dpi_x: 96.0_f32, dpi_y: 96.0_f32)
      sz_u64 = (32_u64 << 32_u64) | 32_u64
      _ = Ffi.call_system[Int32](wc.com_vtable_fn(d2d_rt, 4), d2d_rt, sz_u64, mask_src, 32_u32, Mem.addr_of(bp), Mem.addr_of(mask_bmp))
      free_mem(mask_src)
    end
    if !Ffi.null?(br_wh) && !Ffi.null?(mask_bmp)
      Ffi.call_system[Void](wc.com_vtable_fn(d2d_rt, 48), d2d_rt) # BeginDraw
      Ffi.call_system[Void](wc.com_vtable_fn(d2d_rt, 47), d2d_rt, Mem.addr_of(c_bg))
      Ffi.call_system[Void](wc.com_vtable_fn(d2d_rt, 32), d2d_rt, 1_u32) # ALIASED (required by FillOpacityMask)
      mut dst_r = wabi.D2d1Vec4F.new(a: 16.0_f32, b: 16.0_f32, c: 48.0_f32, d: 48.0_f32)
      # ID2D1RenderTarget::FillOpacityMask is vtable slot 25 (NOT 38 = SetTags!)
      Ffi.call_system[Void](wc.com_vtable_fn(d2d_rt, 25), d2d_rt, mask_bmp, br_wh, 0_u32, Mem.addr_of(dst_r), Ffi.null)
      if Ffi.call_system[Int32](wc.com_vtable_fn(d2d_rt, 49), d2d_rt, Ffi.null, Ffi.null) >= 0_i32
        ok = readback_tex_bgra!(b.dev, b.ctx, rt_tex, 64_u32, 64_u32, out_px)
      end
    end
    wc.com_release(mask_bmp); wc.com_release(br_wh); wc.com_release(d2d_rt)
  end
  wc.com_release(rt_tex)
  ok
end

# ---- Tests 9..11: DirectWrite DrawText (Grayscale=2, ClearType=1, Aliased=3) ----
trusted def run_dwrite_text(b: GpuBackend, aa_mode: UInt32, text: StrView, out_px: RawPtr) -> Bool
  rt_tex = create_rt_tex(b.dev, 128_u32, 48_u32, 1_u32)
  return false if Ffi.null?(rt_tex)
  d2d_rt = create_d2d_rt(b, rt_tex)
  mut ok = false
  if !Ffi.null?(d2d_rt) && !Ffi.null?(b.dw_fmt)
    mut c_bg = wabi.D2d1Vec4F.new(a: 0.06_f32, b: 0.06_f32, c: 0.10_f32, d: 1.0_f32)
    mut c_wh = wabi.D2d1Vec4F.new(a: 1.0_f32, b: 1.0_f32, c: 1.0_f32, d: 1.0_f32)
    mut br_wh: RawPtr = Ffi.null
    _ = Ffi.call_system[Int32](wc.com_vtable_fn(d2d_rt, 8), d2d_rt, Mem.addr_of(c_wh), Ffi.null, Mem.addr_of(br_wh))
    if !Ffi.null?(br_wh)
      mut w_txt: FixedArray[UInt16, 32] = FixedArray.filled(0_u16)
      copy_sv_wstr!(Mem.addr_of(w_txt), 32, text)
      mut layout_r = wabi.D2d1Vec4F.new(a: 4.0_f32, b: 6.0_f32, c: 124.0_f32, d: 44.0_f32)
      Ffi.call_system[Void](wc.com_vtable_fn(d2d_rt, 48), d2d_rt) # BeginDraw
      Ffi.call_system[Void](wc.com_vtable_fn(d2d_rt, 47), d2d_rt, Mem.addr_of(c_bg))
      Ffi.call_system[Void](wc.com_vtable_fn(d2d_rt, 34), d2d_rt, aa_mode) # SetTextAntialiasMode
      Ffi.call_system[Void](wc.com_vtable_fn(d2d_rt, 27), d2d_rt, Mem.addr_of(w_txt), text.len.to_u32, b.dw_fmt, Mem.addr_of(layout_r), br_wh, 0_u32, 0_u32)
      if Ffi.call_system[Int32](wc.com_vtable_fn(d2d_rt, 49), d2d_rt, Ffi.null, Ffi.null) >= 0_i32
        ok = readback_tex_bgra!(b.dev, b.ctx, rt_tex, 128_u32, 48_u32, out_px)
      end
    end
    wc.com_release(br_wh); wc.com_release(d2d_rt)
  end
  wc.com_release(rt_tex)
  ok
end

# ---- Test 12 (Bug F): Direct2D 1.1 ID2D1DeviceContext Black Text into A8_UNORM RTV (Win11 XAML!) ----
trusted def run_d2d11_a8_rtv_black_text(b: GpuBackend, out_px: RawPtr) -> Bool
  return false if Ffi.null?(b.dev) || Ffi.null?(b.ctx) || Ffi.null?(b.d2d_fac) || Ffi.null?(b.dw_fmt) || Ffi.null?(out_px)
  mut fac1: RawPtr = Ffi.null
  mut iid_f1 = wabi.iid_id2d1_factory1()
  if Ffi.call_system[Int32](wc.com_vtable_fn(b.d2d_fac, 0), b.d2d_fac, Mem.addr_of(iid_f1), Mem.addr_of(fac1)) < 0_i32 || Ffi.null?(fac1)
    return false
  end
  mut dxgi_dev: RawPtr = Ffi.null
  mut iid_d = wabi.iid_idxgi_device()
  _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 0), b.dev, Mem.addr_of(iid_d), Mem.addr_of(dxgi_dev))
  mut d2d_dev: RawPtr = Ffi.null
  mut dc: RawPtr = Ffi.null
  if !Ffi.null?(dxgi_dev)
    # ID2D1Factory1::CreateDevice (slot 17) -> ID2D1Device::CreateDeviceContext (slot 4)
    if Ffi.call_system[Int32](wc.com_vtable_fn(fac1, 17), fac1, dxgi_dev, Mem.addr_of(d2d_dev)) >= 0_i32 && !Ffi.null?(d2d_dev)
      _ = Ffi.call_system[Int32](wc.com_vtable_fn(d2d_dev, 4), d2d_dev, 0_u32, Mem.addr_of(dc))
    end
  end
  mut a8_d = wabi.D3d11Texture2dDesc.new(
    width: 128_u32, height: 48_u32, mip_levels: 1_u32, array_size: 1_u32,
    format: DXGI_FORMAT_A8_UNORM, sample_desc: wabi.DxgiSampleDesc.new(count: 1_u32, quality: 0_u32),
    usage: 0_u32, bind_flags: 0x28_u32, cpu_access_flags: 0_u32, misc_flags: 0_u32
  )
  mut a8_tex: RawPtr = Ffi.null
  _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 5), b.dev, Mem.addr_of(a8_d), Ffi.null, Mem.addr_of(a8_tex))
  mut ok = false
  if !Ffi.null?(dc) && !Ffi.null?(a8_tex)
    mut surf: RawPtr = Ffi.null
    mut iid_s = wabi.iid_idxgi_surface()
    if Ffi.call_system[Int32](wc.com_vtable_fn(a8_tex, 0), a8_tex, Mem.addr_of(iid_s), Mem.addr_of(surf)) >= 0_i32 && !Ffi.null?(surf)
      mut bp1 = wabi.D2d1BitmapProps1.new(
        dxgi_format: DXGI_FORMAT_A8_UNORM, alpha_mode: 1_u32,
        dpi_x: 96.0_f32, dpi_y: 96.0_f32, bitmap_options: 1_u32, color_context: Ffi.null
      )
      mut bmp: RawPtr = Ffi.null
      # ID2D1DeviceContext::CreateBitmapFromDxgiSurface (slot 62), SetTarget (slot 74)
      if Ffi.call_system[Int32](wc.com_vtable_fn(dc, 62), dc, surf, Mem.addr_of(bp1), Mem.addr_of(bmp)) >= 0_i32 && !Ffi.null?(bmp)
        Ffi.call_system[Void](wc.com_vtable_fn(dc, 74), dc, bmp)
        mut c_bg = wabi.D2d1Vec4F.new(a: 0.0_f32, b: 0.0_f32, c: 0.0_f32, d: 0.0_f32)
        # BLACK brush (RGB=0, Alpha=1): exact Win11 Light-Theme XAML taskbar/Search/Clock text path!
        mut c_blk = wabi.D2d1Vec4F.new(a: 0.0_f32, b: 0.0_f32, c: 0.0_f32, d: 1.0_f32)
        mut br_blk: RawPtr = Ffi.null
        _ = Ffi.call_system[Int32](wc.com_vtable_fn(dc, 8), dc, Mem.addr_of(c_blk), Ffi.null, Mem.addr_of(br_blk))
        if !Ffi.null?(br_blk)
          mut w_txt: FixedArray[UInt16, 32] = FixedArray.filled(0_u16)
          copy_sv_wstr!(Mem.addr_of(w_txt), 32, "Buscar 12:34")
          mut layout_r = wabi.D2d1Vec4F.new(a: 4.0_f32, b: 6.0_f32, c: 124.0_f32, d: 44.0_f32)
          Ffi.call_system[Void](wc.com_vtable_fn(dc, 48), dc)
          Ffi.call_system[Void](wc.com_vtable_fn(dc, 47), dc, Mem.addr_of(c_bg))
          Ffi.call_system[Void](wc.com_vtable_fn(dc, 34), dc, 2_u32) # GRAYSCALE
          Ffi.call_system[Void](wc.com_vtable_fn(dc, 27), dc, Mem.addr_of(w_txt), 12_u32, b.dw_fmt, Mem.addr_of(layout_r), br_blk, 0_u32, 0_u32)
          if Ffi.call_system[Int32](wc.com_vtable_fn(dc, 49), dc, Ffi.null, Ffi.null) >= 0_i32
            # Read back A8_UNORM into out_px expanded to 0xFFaaaaaa so compare_surfaces verifies every texel!
            mut stg_d = wabi.D3d11Texture2dDesc.new(
              width: 128_u32, height: 48_u32, mip_levels: 1_u32, array_size: 1_u32,
              format: DXGI_FORMAT_A8_UNORM, sample_desc: wabi.DxgiSampleDesc.new(count: 1_u32, quality: 0_u32),
              usage: 3_u32, bind_flags: 0_u32, cpu_access_flags: 0x20000_u32, misc_flags: 0_u32
            )
            mut stg: RawPtr = Ffi.null
            if Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 5), b.dev, Mem.addr_of(stg_d), Ffi.null, Mem.addr_of(stg)) >= 0_i32 && !Ffi.null?(stg)
              Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 47), b.ctx, stg, a8_tex)
              mut mapped = wabi.D3d11MappedSubresource.new(p_data: Ffi.null, row_pitch: 0_u32, depth_pitch: 0_u32)
              if Ffi.call_system[Int32](wc.com_vtable_fn(b.ctx, 14), b.ctx, stg, 0_u32, 1_u32, 0_u32, Mem.addr_of(mapped)) >= 0_i32 && !Ffi.null?(mapped.p_data)
                rp = mapped.row_pitch.to_i64
                mut y: UInt32 = 0_u32
                while y < 48_u32
                  mut x: UInt32 = 0_u32
                  while x < 128_u32
                    av = Mem.volatile_read_u8(Ffi.ptr_add(mapped.p_data, y.to_i64 * rp + x.to_i64)).to_u32
                    px = 0xFF00_0000_u32 | (av << 16_u32) | (av << 8_u32) | av
                    Mem.volatile_write_u32(Ffi.ptr_add(out_px, (y.to_i64 * 128 + x.to_i64) * 4), px)
                    x += 1_u32
                  end
                  y += 1_u32
                end
                Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 15), b.ctx, stg, 0_u32)
                ok = true
              end
              wc.com_release(stg)
            end
          end
          wc.com_release(br_blk)
        end
        Ffi.call_system[Void](wc.com_vtable_fn(dc, 74), dc, Ffi.null)
        wc.com_release(bmp)
      end
      wc.com_release(surf)
    end
  end
  wc.com_release(a8_tex); wc.com_release(dc); wc.com_release(d2d_dev); wc.com_release(dxgi_dev); wc.com_release(fac1)
  ok
end

# ---- Test 13: D3D11 Depth-Stencil (D24_UNORM_S8_UINT, LESS) + ScissorRect Clipping ----
trusted def run_d3d_depth_scissor(b: GpuBackend, out_px: RawPtr) -> Bool
  rt = create_rt_tex(b.dev, 64_u32, 64_u32, 1_u32)
  return false if Ffi.null?(rt)
  mut rtv: RawPtr = Ffi.null
  _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 9), b.dev, rt, Ffi.null, Mem.addr_of(rtv))
  mut ds_td = wabi.D3d11Texture2dDesc.new(
    width: 64_u32, height: 64_u32, mip_levels: 1_u32, array_size: 1_u32,
    format: DXGI_FORMAT_D24_UNORM_S8_UINT, sample_desc: wabi.DxgiSampleDesc.new(count: 1_u32, quality: 0_u32),
    usage: 0_u32, bind_flags: 0x40_u32, cpu_access_flags: 0_u32, misc_flags: 0_u32
  )
  mut ds_tex: RawPtr = Ffi.null; mut dsv: RawPtr = Ffi.null
  _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 5), b.dev, Mem.addr_of(ds_td), Ffi.null, Mem.addr_of(ds_tex))
  if !Ffi.null?(ds_tex)
    _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 10), b.dev, ds_tex, Ffi.null, Mem.addr_of(dsv))
  end
  op_keep = wabi.D3d11DepthStencilOpDesc.new(fail_op: 1_u32, depth_fail_op: 1_u32, pass_op: 1_u32, func: 8_u32)
  mut dss_d = wabi.D3d11DepthStencilDesc.new(
    depth_enable: 1_i32, depth_write_mask: 1_u32, depth_func: 2_u32, # D3D11_COMPARISON_LESS
    stencil_enable: 0_i32, stencil_read_mask: 0xFF_u8, stencil_write_mask: 0xFF_u8,
    _p0: 0_u8, _p1: 0_u8, front_face: op_keep, back_face: op_keep
  )
  mut dss: RawPtr = Ffi.null
  _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 21), b.dev, Mem.addr_of(dss_d), Mem.addr_of(dss))
  mut rs_d = wabi.D3d11RasterizerDesc.new(
    fill_mode: 3_u32, cull_mode: 1_u32, front_ccw: 0_i32, depth_bias: 0_i32,
    depth_bias_clamp: 0.0_f32, slope_scaled_depth_bias: 0.0_f32,
    depth_clip_enable: 1_i32, scissor_enable: 1_i32, multisample_enable: 0_i32, antialiased_line_enable: 0_i32
  )
  mut rs: RawPtr = Ffi.null
  _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 22), b.dev, Mem.addr_of(rs_d), Mem.addr_of(rs))
  # 2 fullscreen tris: id 0..2 at z=0.3 (near, red), id 3..5 at z=0.7 (far, green -> occluded by z=0.3!)
  src: StrView = "struct VO{float4 p:SV_Position;float4 c:COLOR0;};VO VS(uint id:SV_VertexID){VO o;uint k=id%3;float2 p=float2((k==1)?3.0:-1.0,(k==2)?-3.0:1.0);o.p=(id<3)?float4(p,0.3,1):float4(p,0.7,1);o.c=(id<3)?float4(0.9,0.2,0.1,1):float4(0.1,0.9,0.2,1);return o;}float4 PS(VO i):SV_Target{return i.c;}"
  vsb = compile_hlsl(src, "VS", "vs_4_0")
  psb = compile_hlsl(src, "PS", "ps_4_0")
  mut vs: RawPtr = Ffi.null; mut ps: RawPtr = Ffi.null
  mut ok = false
  if !Ffi.null?(rtv) && !Ffi.null?(dsv) && !Ffi.null?(dss) && !Ffi.null?(rs) && !Ffi.null?(vsb) && !Ffi.null?(psb)
    _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 12), b.dev, Ffi.call_system[RawPtr](wc.com_vtable_fn(vsb, 3), vsb), Ffi.call_system[RawPtr](wc.com_vtable_fn(vsb, 4), vsb), Ffi.null, Mem.addr_of(vs))
    _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 15), b.dev, Ffi.call_system[RawPtr](wc.com_vtable_fn(psb, 3), psb), Ffi.call_system[RawPtr](wc.com_vtable_fn(psb, 4), psb), Ffi.null, Mem.addr_of(ps))
    if !Ffi.null?(vs) && !Ffi.null?(ps)
      mut clr = wabi.D2d1Vec4F.new(a: 0.05_f32, b: 0.05_f32, c: 0.2_f32, d: 1.0_f32)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 50), b.ctx, rtv, Mem.addr_of(clr))
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 53), b.ctx, dsv, 1_u32, 1.0_f32, 0_u32) # ClearDepthStencilView(1.0)
      mut rtv_s: RawPtr = rtv
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 33), b.ctx, 1_u32, Mem.addr_of(rtv_s), dsv)
      mut vp = wabi.D3d11Viewport.new(top_left_x: 0.0_f32, top_left_y: 0.0_f32, width: 64.0_f32, height: 64.0_f32, min_depth: 0.0_f32, max_depth: 1.0_f32)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 44), b.ctx, 1_u32, Mem.addr_of(vp))
      mut sc = wabi.D3d11Rect.new(left: 16_i32, top: 16_i32, right: 48_i32, bottom: 48_i32)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 45), b.ctx, 1_u32, Mem.addr_of(sc))
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 43), b.ctx, rs)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 36), b.ctx, dss, 0_u32)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 35), b.ctx, Ffi.null, Ffi.null, 0xFFFF_FFFF_u32)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 17), b.ctx, Ffi.null)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 24), b.ctx, 4_u32)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 11), b.ctx, vs, Ffi.null, 0_u32)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 9), b.ctx, ps, Ffi.null, 0_u32)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 13), b.ctx, 6_u32, 0_u32)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 43), b.ctx, Ffi.null)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 36), b.ctx, Ffi.null, 0_u32)
      ok = readback_tex_bgra!(b.dev, b.ctx, rt, 64_u32, 64_u32, out_px)
    end
  end
  wc.com_release(ps); wc.com_release(vs); wc.com_release(psb); wc.com_release(vsb)
  wc.com_release(rs); wc.com_release(dss); wc.com_release(dsv); wc.com_release(ds_tex)
  wc.com_release(rtv); wc.com_release(rt)
  ok
end

# ---- Test 14: D3D11 Dynamic ConstantBuffer + sRGB RTV (B8G8R8A8_UNORM_SRGB) ----
trusted def run_d3d_cb_srgb(b: GpuBackend, out_px: RawPtr) -> Bool
  mut td = wabi.D3d11Texture2dDesc.new(
    width: 64_u32, height: 64_u32, mip_levels: 1_u32, array_size: 1_u32,
    format: DXGI_FORMAT_B8G8R8A8_UNORM_SRGB, sample_desc: wabi.DxgiSampleDesc.new(count: 1_u32, quality: 0_u32),
    usage: 0_u32, bind_flags: 0x20_u32, cpu_access_flags: 0_u32, misc_flags: 0_u32
  )
  mut rt: RawPtr = Ffi.null; mut rtv: RawPtr = Ffi.null
  _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 5), b.dev, Mem.addr_of(td), Ffi.null, Mem.addr_of(rt))
  return false if Ffi.null?(rt)
  _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 9), b.dev, rt, Ffi.null, Mem.addr_of(rtv))
  mut bd = wabi.D3d11BufferDesc.new(byte_width: 64_u32, usage: 2_u32, bind_flags: 4_u32, cpu_access_flags: 0x10000_u32, misc_flags: 0_u32, structure_byte_stride: 0_u32)
  mut cb: RawPtr = Ffi.null
  _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 3), b.dev, Mem.addr_of(bd), Ffi.null, Mem.addr_of(cb))
  mut ok = false
  if !Ffi.null?(rtv) && !Ffi.null?(cb)
    mut mapped = wabi.D3d11MappedSubresource.new(p_data: Ffi.null, row_pitch: 0_u32, depth_pitch: 0_u32)
    if Ffi.call_system[Int32](wc.com_vtable_fn(b.ctx, 14), b.ctx, cb, 0_u32, 4_u32, 0_u32, Mem.addr_of(mapped)) >= 0_i32 && !Ffi.null?(mapped.p_data)
      # Linear (0.5, 0.25, 0.1, 1.0) -> sRGB encodes noticeably brighter (~0.735, 0.537, 0.349)
      Mem.volatile_write_u32(Ffi.ptr_add(mapped.p_data, 0), 0x3F00_0000_u32)  # 0.5f
      Mem.volatile_write_u32(Ffi.ptr_add(mapped.p_data, 4), 0x3E80_0000_u32)  # 0.25f
      Mem.volatile_write_u32(Ffi.ptr_add(mapped.p_data, 8), 0x3DCC_CCCD_u32)  # 0.1f
      Mem.volatile_write_u32(Ffi.ptr_add(mapped.p_data, 12), 0x3F80_0000_u32) # 1.0f
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 15), b.ctx, cb, 0_u32)
    end
    vsb = compile_hlsl("float4 VS(uint id:SV_VertexID):SV_Position{float2 p=float2((id==1)?3.0:-1.0,(id==2)?-3.0:1.0);return float4(p,0,1);}", "VS", "vs_4_0")
    psb = compile_hlsl("cbuffer C:register(b0){float4 col;};float4 PS(float4 p:SV_Position):SV_Target{return col;}", "PS", "ps_4_0")
    mut vs: RawPtr = Ffi.null; mut ps: RawPtr = Ffi.null
    if !Ffi.null?(vsb) && !Ffi.null?(psb)
      _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 12), b.dev, Ffi.call_system[RawPtr](wc.com_vtable_fn(vsb, 3), vsb), Ffi.call_system[RawPtr](wc.com_vtable_fn(vsb, 4), vsb), Ffi.null, Mem.addr_of(vs))
      _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 15), b.dev, Ffi.call_system[RawPtr](wc.com_vtable_fn(psb, 3), psb), Ffi.call_system[RawPtr](wc.com_vtable_fn(psb, 4), psb), Ffi.null, Mem.addr_of(ps))
      if !Ffi.null?(vs) && !Ffi.null?(ps)
        bind_fullscreen_rt!(b.ctx, rtv, 64_u32, 64_u32, 0.0_f32, 0.0_f32, 0.0_f32)
        mut cb_s: RawPtr = cb
        Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 11), b.ctx, vs, Ffi.null, 0_u32)
        Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 9), b.ctx, ps, Ffi.null, 0_u32)
        Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 16), b.ctx, 0_u32, 1_u32, Mem.addr_of(cb_s))
        Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 13), b.ctx, 3_u32, 0_u32)
        # CopyResource sRGB -> UNORM_SRGB staging readback
        mut stg_d = wabi.D3d11Texture2dDesc.new(
          width: 64_u32, height: 64_u32, mip_levels: 1_u32, array_size: 1_u32,
          format: DXGI_FORMAT_B8G8R8A8_UNORM_SRGB, sample_desc: wabi.DxgiSampleDesc.new(count: 1_u32, quality: 0_u32),
          usage: 3_u32, bind_flags: 0_u32, cpu_access_flags: 0x20000_u32, misc_flags: 0_u32
        )
        mut stg: RawPtr = Ffi.null
        if Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 5), b.dev, Mem.addr_of(stg_d), Ffi.null, Mem.addr_of(stg)) >= 0_i32 && !Ffi.null?(stg)
          Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 47), b.ctx, stg, rt)
          mut m2 = wabi.D3d11MappedSubresource.new(p_data: Ffi.null, row_pitch: 0_u32, depth_pitch: 0_u32)
          if Ffi.call_system[Int32](wc.com_vtable_fn(b.ctx, 14), b.ctx, stg, 0_u32, 1_u32, 0_u32, Mem.addr_of(m2)) >= 0_i32 && !Ffi.null?(m2.p_data)
            rp = m2.row_pitch.to_i64
            mut y: UInt32 = 0_u32
            while y < 64_u32
              mut x: UInt32 = 0_u32
              while x < 64_u32
                px = Mem.volatile_read_u32(Ffi.ptr_add(m2.p_data, y.to_i64 * rp + x.to_i64 * 4))
                Mem.volatile_write_u32(Ffi.ptr_add(out_px, (y.to_i64 * 64 + x.to_i64) * 4), px)
                x += 1_u32
              end
              y += 1_u32
            end
            Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 15), b.ctx, stg, 0_u32)
            ok = true
          end
          wc.com_release(stg)
        end
      end
    end
    wc.com_release(ps); wc.com_release(vs); wc.com_release(psb); wc.com_release(vsb)
  end
  wc.com_release(cb); wc.com_release(rtv); wc.com_release(rt)
  ok
end

# ---- Test 15: Direct2D LinearGradientBrush + PushAxisAlignedClip + FillRoundedRectangle ----
trusted def run_d2d_grad_clip(b: GpuBackend, out_px: RawPtr) -> Bool
  rt_tex = create_rt_tex(b.dev, 64_u32, 64_u32, 1_u32)
  return false if Ffi.null?(rt_tex)
  d2d_rt = create_d2d_rt(b, rt_tex)
  mut ok = false
  if !Ffi.null?(d2d_rt)
    mut stops: FixedArray[wabi.D2d1GradientStop, 2] = FixedArray.filled(
      wabi.D2d1GradientStop.new(position: 0.0_f32, r: 0.1_f32, g: 0.4_f32, b: 0.95_f32, a: 1.0_f32)
    )
    stops[1] = wabi.D2d1GradientStop.new(position: 1.0_f32, r: 0.95_f32, g: 0.6_f32, b: 0.1_f32, a: 1.0_f32)
    mut gsc: RawPtr = Ffi.null
    # CreateGradientStopCollection (slot 9): stops, count, gamma=0 (2.2), extendMode=0 (CLAMP), out
    _ = Ffi.call_system[Int32](wc.com_vtable_fn(d2d_rt, 9), d2d_rt, Mem.addr_of(stops), 2_u32, 0_u32, 0_u32, Mem.addr_of(gsc))
    mut lbr: RawPtr = Ffi.null
    if !Ffi.null?(gsc)
      mut lgp = wabi.D2d1LinearGradientBrushProps.new(start_x: 4.0_f32, start_y: 4.0_f32, end_x: 60.0_f32, end_y: 60.0_f32)
      # CreateLinearGradientBrush (slot 10): lgProps*, brushProps*(NULL), gsc, out
      _ = Ffi.call_system[Int32](wc.com_vtable_fn(d2d_rt, 10), d2d_rt, Mem.addr_of(lgp), Ffi.null, gsc, Mem.addr_of(lbr))
    end
    if !Ffi.null?(lbr)
      mut c_bg = wabi.D2d1Vec4F.new(a: 0.04_f32, b: 0.04_f32, c: 0.06_f32, d: 1.0_f32)
      mut clip_r = wabi.D2d1Vec4F.new(a: 8.0_f32, b: 8.0_f32, c: 56.0_f32, d: 56.0_f32)
      mut rr = wabi.D2d1RoundedRect.new(left: 4.0_f32, top: 4.0_f32, right: 60.0_f32, bottom: 60.0_f32, rx: 12.0_f32, ry: 12.0_f32)
      Ffi.call_system[Void](wc.com_vtable_fn(d2d_rt, 48), d2d_rt) # BeginDraw
      Ffi.call_system[Void](wc.com_vtable_fn(d2d_rt, 47), d2d_rt, Mem.addr_of(c_bg))
      Ffi.call_system[Void](wc.com_vtable_fn(d2d_rt, 45), d2d_rt, Mem.addr_of(clip_r), 0_u32) # PushAxisAlignedClip
      Ffi.call_system[Void](wc.com_vtable_fn(d2d_rt, 19), d2d_rt, Mem.addr_of(rr), lbr)      # FillRoundedRectangle
      Ffi.call_system[Void](wc.com_vtable_fn(d2d_rt, 46), d2d_rt)                             # PopAxisAlignedClip
      if Ffi.call_system[Int32](wc.com_vtable_fn(d2d_rt, 49), d2d_rt, Ffi.null, Ffi.null) >= 0_i32
        ok = readback_tex_bgra!(b.dev, b.ctx, rt_tex, 64_u32, 64_u32, out_px)
      end
    end
    wc.com_release(lbr); wc.com_release(gsc); wc.com_release(d2d_rt)
  end
  wc.com_release(rt_tex)
  ok
end

# ---- Test 16 (Bug G1): Guest D3D11 Clear+Flush SHM RPC Latency (< 5 ms avg, catches 15.6 ms Sleep(1) stall!) ----
trusted def run_d3d_rpc_pacing(b: GpuBackend) -> Bool
  rt = create_rt_tex(b.dev, 64_u32, 64_u32, 1_u32)
  return false if Ffi.null?(rt)
  mut rtv: RawPtr = Ffi.null
  _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 9), b.dev, rt, Ffi.null, Mem.addr_of(rtv))
  mut ok = false
  if !Ffi.null?(rtv)
    mut clr = wabi.D2d1Vec4F.new(a: 0.2_f32, b: 0.4_f32, c: 0.6_f32, d: 1.0_f32)
    # Warmup 2 flushes
    Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 50), b.ctx, rtv, Mem.addr_of(clr))
    Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 111), b.ctx)
    Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 50), b.ctx, rtv, Mem.addr_of(clr))
    Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 111), b.ctx)
    mut freq: UInt64 = 10000000_u64
    mut t0: UInt64 = 0_u64
    mut t1: UInt64 = 0_u64
    _ = kernel32_mem.qpc_freq(Mem.addr_of(freq))
    _ = kernel32_mem.qpc_now(Mem.addr_of(t0))
    mut i: UInt32 = 0_u32
    while i < 20_u32
      clr.a = if (i & 1_u32) == 0_u32 then 0.2_f32 else 0.8_f32 end
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 50), b.ctx, rtv, Mem.addr_of(clr))
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 111), b.ctx)
      i += 1_u32
    end
    _ = kernel32_mem.qpc_now(Mem.addr_of(t1))
    if freq > 0_u64 && t1 >= t0
      # Total 20 Clear+Flush iterations must complete in < 100 ms (< 5 ms/iter; Bug G1 took ~640 ms!)
      # Compare (t1 - t0) * 10 < freq to avoid 64-bit __udivdi3 on freestanding i686!
      ok = (t1 - t0) * 10_u64 < freq
    end
  end
  wc.com_release(rtv); wc.com_release(rt)
  ok
end

# ---- Test 17 (Fase 2.1): Multiple Render Targets (2 RTVs) + IndependentBlendEnable ----
# RT0: alpha blend enabled (SRC_ALPHA / INV_SRC_ALPHA, write mask 0xF)
# RT1: blend disabled, write mask 0x5 (R|B only, preserving cleared G and A!)
trusted def run_d3d_mrt_indep_blend(b: GpuBackend, out_px0: RawPtr, out_px1: RawPtr) -> Bool
  rt0 = create_rt_tex(b.dev, 64_u32, 64_u32, 1_u32)
  rt1 = create_rt_tex(b.dev, 64_u32, 64_u32, 1_u32)
  if Ffi.null?(rt0) || Ffi.null?(rt1)
    wc.com_release(rt1); wc.com_release(rt0)
    return false
  end
  mut rtv0: RawPtr = Ffi.null; mut rtv1: RawPtr = Ffi.null
  _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 9), b.dev, rt0, Ffi.null, Mem.addr_of(rtv0))
  _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 9), b.dev, rt1, Ffi.null, Mem.addr_of(rtv1))
  zrt = wabi.D3d11RtBlendDesc.new(blend_enable: 0_i32, src_blend: 2_u32, dest_blend: 1_u32, blend_op: 1_u32, src_blend_alpha: 2_u32, dest_blend_alpha: 1_u32, blend_op_alpha: 1_u32, render_target_write_mask: 15_u8, _p0: 0_u8, _p1: 0_u8, _p2: 0_u8)
  mut bdesc = wabi.D3d11BlendDesc.new(alpha_to_coverage_enable: 0_i32, independent_blend_enable: 1_i32, render_target: FixedArray.filled(zrt))
  # RT0: BlendEnable=1, SrcBlend=SRC_ALPHA(5), DestBlend=INV_SRC_ALPHA(6), BlendOp=ADD(1), SrcAlpha=ONE(2), DstAlpha=ZERO(1), WriteMask=0xF
  bdesc.render_target[0] = wabi.D3d11RtBlendDesc.new(blend_enable: 1_i32, src_blend: 5_u32, dest_blend: 6_u32, blend_op: 1_u32, src_blend_alpha: 2_u32, dest_blend_alpha: 1_u32, blend_op_alpha: 1_u32, render_target_write_mask: 15_u8, _p0: 0_u8, _p1: 0_u8, _p2: 0_u8)
  # RT1: BlendEnable=0, WriteMask=0x5 (R|B only)
  bdesc.render_target[1] = wabi.D3d11RtBlendDesc.new(blend_enable: 0_i32, src_blend: 2_u32, dest_blend: 1_u32, blend_op: 1_u32, src_blend_alpha: 2_u32, dest_blend_alpha: 1_u32, blend_op_alpha: 1_u32, render_target_write_mask: 5_u8, _p0: 0_u8, _p1: 0_u8, _p2: 0_u8)
  mut bs: RawPtr = Ffi.null
  _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 20), b.dev, Mem.addr_of(bdesc), Mem.addr_of(bs))
  vsb = compile_hlsl("float4 VS(uint id:SV_VertexID):SV_Position{float2 p=float2((id==1)?3.0:-1.0,(id==2)?-3.0:1.0);return float4(p,0,1);}", "VS", "vs_4_0")
  psb = compile_hlsl("struct PO{float4 c0:SV_Target0;float4 c1:SV_Target1;};PO PS(float4 p:SV_Position){PO o;o.c0=float4(0.9,0.1,0.2,0.5);o.c1=float4(0.1,0.9,0.9,0.2);return o;}", "PS", "ps_4_0")
  mut vs: RawPtr = Ffi.null; mut ps: RawPtr = Ffi.null
  mut ok = false
  if !Ffi.null?(rtv0) && !Ffi.null?(rtv1) && !Ffi.null?(bs) && !Ffi.null?(vsb) && !Ffi.null?(psb)
    _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 12), b.dev, Ffi.call_system[RawPtr](wc.com_vtable_fn(vsb, 3), vsb), Ffi.call_system[RawPtr](wc.com_vtable_fn(vsb, 4), vsb), Ffi.null, Mem.addr_of(vs))
    _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 15), b.dev, Ffi.call_system[RawPtr](wc.com_vtable_fn(psb, 3), psb), Ffi.call_system[RawPtr](wc.com_vtable_fn(psb, 4), psb), Ffi.null, Mem.addr_of(ps))
    if !Ffi.null?(vs) && !Ffi.null?(ps)
      mut clr0 = wabi.D2d1Vec4F.new(a: 0.2_f32, b: 0.4_f32, c: 0.6_f32, d: 1.0_f32)
      mut clr1 = wabi.D2d1Vec4F.new(a: 0.8_f32, b: 0.2_f32, c: 0.1_f32, d: 1.0_f32)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 50), b.ctx, rtv0, Mem.addr_of(clr0))
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 50), b.ctx, rtv1, Mem.addr_of(clr1))
      mut rtvs: FixedArray[RawPtr, 2] = FixedArray.filled(Ffi.null)
      rtvs[0] = rtv0
      rtvs[1] = rtv1
      mut vp = wabi.D3d11Viewport.new(top_left_x: 0.0_f32, top_left_y: 0.0_f32, width: 64.0_f32, height: 64.0_f32, min_depth: 0.0_f32, max_depth: 1.0_f32)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 33), b.ctx, 2_u32, Mem.addr_of(rtvs), Ffi.null)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 44), b.ctx, 1_u32, Mem.addr_of(vp))
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 35), b.ctx, bs, Ffi.null, 0xFFFF_FFFF_u32)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 17), b.ctx, Ffi.null)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 24), b.ctx, 4_u32)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 11), b.ctx, vs, Ffi.null, 0_u32)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 9), b.ctx, ps, Ffi.null, 0_u32)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 13), b.ctx, 3_u32, 0_u32)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 35), b.ctx, Ffi.null, Ffi.null, 0xFFFF_FFFF_u32)
      ok0 = readback_tex_bgra!(b.dev, b.ctx, rt0, 64_u32, 64_u32, out_px0)
      ok1 = readback_tex_bgra!(b.dev, b.ctx, rt1, 64_u32, 64_u32, out_px1)
      ok = ok0 && ok1
    end
  end
  wc.com_release(ps); wc.com_release(vs); wc.com_release(psb); wc.com_release(vsb); wc.com_release(bs)
  wc.com_release(rtv1); wc.com_release(rtv0); wc.com_release(rt1); wc.com_release(rt0)
  ok
end

# ----------------------------------------------------------------------------
# 17. Fase 2.2: Compute Shader (RWByteAddressBuffer UAV) + GenerateMips (64x64 -> mip1/mip3)
# ----------------------------------------------------------------------------
#[repr(C)]
struct D3d11UavDesc
  format: UInt32
  view_dimension: UInt32
  u0: UInt32
  u1: UInt32
  u2: UInt32
end

trusted def readback_tex_mip_bgra!(dev: RawPtr, ctx: RawPtr, src_tex: RawPtr, subres: UInt32, w: UInt32, h: UInt32, out_px: RawPtr) -> Bool
  return false if Ffi.null?(src_tex) || Ffi.null?(out_px)
  mut stg_d = wabi.D3d11Texture2dDesc.new(
    width: w, height: h, mip_levels: 1_u32, array_size: 1_u32,
    format: DXGI_FORMAT_B8G8R8A8_UNORM,
    sample_desc: wabi.DxgiSampleDesc.new(count: 1_u32, quality: 0_u32),
    usage: 3_u32, bind_flags: 0_u32, cpu_access_flags: 0x20000_u32, misc_flags: 0_u32
  )
  mut stg: RawPtr = Ffi.null
  hr = Ffi.call_system[Int32](wc.com_vtable_fn(dev, 5), dev, Mem.addr_of(stg_d), Ffi.null, Mem.addr_of(stg))
  return false if hr < 0_i32 || Ffi.null?(stg)
  # CopySubresourceRegion(stg, 0, 0, 0, 0, src_tex, subres, NULL) -> vtable slot 46
  Ffi.call_system[Void](wc.com_vtable_fn(ctx, 46), ctx, stg, 0_u32, 0_u32, 0_u32, 0_u32, src_tex, subres, Ffi.null)
  mut mapped = wabi.D3d11MappedSubresource.new(p_data: Ffi.null, row_pitch: 0_u32, depth_pitch: 0_u32)
  hr_m = Ffi.call_system[Int32](wc.com_vtable_fn(ctx, 14), ctx, stg, 0_u32, 1_u32, 0_u32, Mem.addr_of(mapped))
  mut ok = false
  if hr_m >= 0_i32 && !Ffi.null?(mapped.p_data)
    rp = mapped.row_pitch.to_i64
    mut y: UInt32 = 0_u32
    while y < h
      mut x: UInt32 = 0_u32
      while x < w
        px = Mem.volatile_read_u32(Ffi.ptr_add(mapped.p_data, y.to_i64 * rp + x.to_i64 * 4))
        Mem.volatile_write_u32(Ffi.ptr_add(out_px, (y.to_i64 * w.to_i64 + x.to_i64) * 4), px)
        x += 1_u32
      end
      y += 1_u32
    end
    Ffi.call_system[Void](wc.com_vtable_fn(ctx, 15), ctx, stg, 0_u32)
    ok = true
  end
  wc.com_release(stg)
  ok
end

trusted def run_d3d_cs_uav_mips(b: GpuBackend, out_uav32: RawPtr, out_mip1: RawPtr, out_mip3: RawPtr) -> Bool
  # Part A: Compute Shader writing 32 uint32 pattern into RWByteAddressBuffer UAV (Dispatch(4,1,1))
  cs_src = "RWByteAddressBuffer outBuf : register(u0); [numthreads(8,1,1)] void main(uint3 dtid : SV_DispatchThreadID) { uint i = dtid.x; uint v = (i * 16843009u) ^ 2774143540u; outBuf.Store(i * 4u, v); }"
  csb = compile_hlsl(cs_src, "main", "cs_5_0")
  return false if Ffi.null?(csb)

  mut cs: RawPtr = Ffi.null
  mut uav_buf: RawPtr = Ffi.null
  mut stg_buf: RawPtr = Ffi.null
  mut uav: RawPtr = Ffi.null
  mut ok_cs = false

  hr_cs = Ffi.call_system[Int32](
    wc.com_vtable_fn(b.dev, 18), b.dev,
    Ffi.call_system[RawPtr](wc.com_vtable_fn(csb, 3), csb),
    Ffi.call_system[RawPtr](wc.com_vtable_fn(csb, 4), csb),
    Ffi.null, Mem.addr_of(cs)
  )
  mut bd = wabi.D3d11BufferDesc.new(
    byte_width: 128_u32, usage: 0_u32, bind_flags: 0x80_u32,
    cpu_access_flags: 0_u32, misc_flags: 0x20_u32, structure_byte_stride: 0_u32
  )
  hr_ub = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 3), b.dev, Mem.addr_of(bd), Ffi.null, Mem.addr_of(uav_buf))
  mut sd = wabi.D3d11BufferDesc.new(
    byte_width: 128_u32, usage: 3_u32, bind_flags: 0_u32,
    cpu_access_flags: 0x20000_u32, misc_flags: 0_u32, structure_byte_stride: 0_u32
  )
  hr_sb = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 3), b.dev, Mem.addr_of(sd), Ffi.null, Mem.addr_of(stg_buf))
  if hr_cs >= 0_i32 && hr_ub >= 0_i32 && hr_sb >= 0_i32 && !Ffi.null?(cs) && !Ffi.null?(uav_buf) && !Ffi.null?(stg_buf)
    # D3D11_UNORDERED_ACCESS_VIEW_DESC: Format=R32_TYPELESS(39), ViewDimension=BUFFER(1), First=0, Num=32, Flags=RAW(1)
    mut ud = D3d11UavDesc.new(format: 39_u32, view_dimension: 1_u32, u0: 0_u32, u1: 32_u32, u2: 1_u32)
    hr_uav = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 8), b.dev, uav_buf, Mem.addr_of(ud), Mem.addr_of(uav))
    if hr_uav >= 0_i32 && !Ffi.null?(uav)
      mut uavs: FixedArray[RawPtr, 1] = FixedArray.filled(uav)
      mut null_uavs: FixedArray[RawPtr, 1] = FixedArray.filled(Ffi.null)
      # CSSetUnorderedAccessViews (slot 68), CSSetShader (slot 69), Dispatch(4,1,1) (slot 41)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 68), b.ctx, 0_u32, 1_u32, Mem.addr_of(uavs), Ffi.null)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 69), b.ctx, cs, Ffi.null, 0_u32)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 41), b.ctx, 4_u32, 1_u32, 1_u32)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 68), b.ctx, 0_u32, 1_u32, Mem.addr_of(null_uavs), Ffi.null)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 69), b.ctx, Ffi.null, Ffi.null, 0_u32)
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 47), b.ctx, stg_buf, uav_buf)
      mut mapped = wabi.D3d11MappedSubresource.new(p_data: Ffi.null, row_pitch: 0_u32, depth_pitch: 0_u32)
      hr_m = Ffi.call_system[Int32](wc.com_vtable_fn(b.ctx, 14), b.ctx, stg_buf, 0_u32, 1_u32, 0_u32, Mem.addr_of(mapped))
      if hr_m >= 0_i32 && !Ffi.null?(mapped.p_data)
        mut i: Int64 = 0
        while i < 32
          Mem.volatile_write_u32(Ffi.ptr_add(out_uav32, i * 4), Mem.volatile_read_u32(Ffi.ptr_add(mapped.p_data, i * 4)))
          i += 1
        end
        Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 15), b.ctx, stg_buf, 0_u32)
        ok_cs = true
      end
    end
  end
  wc.com_release(uav); wc.com_release(stg_buf); wc.com_release(uav_buf); wc.com_release(cs); wc.com_release(csb)
  return false if !ok_cs

  # Part B: 64x64 mipmapped Texture2D (BindFlags=SRV|RTV, MiscFlags=GENERATE_MIPS), 2x2 color checkerboard -> GenerateMips
  mut td = wabi.D3d11Texture2dDesc.new(
    width: 64_u32, height: 64_u32, mip_levels: 0_u32, array_size: 1_u32,
    format: DXGI_FORMAT_B8G8R8A8_UNORM,
    sample_desc: wabi.DxgiSampleDesc.new(count: 1_u32, quality: 0_u32),
    usage: 0_u32, bind_flags: 0x28_u32, cpu_access_flags: 0_u32, misc_flags: 0x01_u32
  )
  mut mtex: RawPtr = Ffi.null
  mut srv: RawPtr = Ffi.null
  mut ok_mips = false
  hr_t = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 5), b.dev, Mem.addr_of(td), Ffi.null, Mem.addr_of(mtex))
  if hr_t >= 0_i32 && !Ffi.null?(mtex)
    init_px = alloc_zero(64 * 64 * 4)
    if !Ffi.null?(init_px)
      mut y: UInt32 = 0_u32
      while y < 64_u32
        mut x: UInt32 = 0_u32
        while x < 64_u32
          # 2x2 color checkerboard across 4 quadrants (tests spatial placement + linear mip downsampling!)
          c = if (x & 1_u32) == 0_u32 && (y & 1_u32) == 0_u32
            0xFF00_00FF_u32 # Red (BGRA)
          elsif (x & 1_u32) == 1_u32 && (y & 1_u32) == 0_u32
            0xFF00_FF00_u32 # Green
          elsif (x & 1_u32) == 0_u32 && (y & 1_u32) == 1_u32
            0xFFFF_0000_u32 # Blue
          else
            0xFFFF_FFFF_u32 # White
          end
          Mem.volatile_write_u32(Ffi.ptr_add(init_px, (y.to_i64 * 64 + x.to_i64) * 4), c)
          x += 1_u32
        end
        y += 1_u32
      end
      # UpdateSubresource(mtex, 0, NULL, init_px, 64*4, 0) -> slot 48
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 48), b.ctx, mtex, 0_u32, Ffi.null, init_px, 256_u32, 0_u32)
      free_mem(init_px)

      hr_s = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 7), b.dev, mtex, Ffi.null, Mem.addr_of(srv))
      if hr_s >= 0_i32 && !Ffi.null?(srv)
        # GenerateMips(srv) -> slot 54
        Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 54), b.ctx, srv)
        ok1 = readback_tex_mip_bgra!(b.dev, b.ctx, mtex, 1_u32, 32_u32, 32_u32, out_mip1)
        ok3 = readback_tex_mip_bgra!(b.dev, b.ctx, mtex, 3_u32, 8_u32, 8_u32, out_mip3)
        ok_mips = ok1 && ok3
      end
    end
  end
  wc.com_release(srv); wc.com_release(mtex)
  ok_mips
end

trusted def compare_u32_exact(a: RawPtr, b: RawPtr, count: UInt32) -> Bool
  mut i: UInt32 = 0_u32
  while i < count
    va = Mem.volatile_read_u32(Ffi.ptr_add(a, i.to_i64 * 4))
    vb = Mem.volatile_read_u32(Ffi.ptr_add(b, i.to_i64 * 4))
    return false if va != vb
    i += 1_u32
  end
  # Also assert non-zero expected pattern at index 0: (0 * 0x01010101) ^ 0xA55A1234
  Mem.volatile_read_u32(a) == 0xA55A_1234_u32
end

#[repr(C)]
struct D3d11QueryDesc
  query: UInt32
  misc_flags: UInt32
end

#[repr(C)]
struct D3d11QueryDataTimestampDisjoint
  frequency: UInt64
  disjoint: UInt32
  _pad: UInt32
end

# ---- Test 19 (Fase 2.3 + Fase 2.4): Dynamic Texture2D Shadow/Dirty-Row + GPU Queries ----
trusted def poll_query_data!(ctx: RawPtr, q: RawPtr, p_data: RawPtr, data_sz: UInt32) -> Bool
  mut tries: UInt32 = 0_u32
  while tries < 2000_u32
    hr = Ffi.call_system[Int32](wc.com_vtable_fn(ctx, 29), ctx, q, p_data, data_sz, 0_u32)
    return true if hr == 0_i32
    return false if hr < 0_i32
    tries += 1_u32
  end
  false
end

trusted def run_d3d_query_dyn_tex2d(b: GpuBackend, out_px: RawPtr) -> Bool
  rt = create_rt_tex(b.dev, 64_u32, 64_u32, 1_u32)
  return false if Ffi.null?(rt)
  mut rtv: RawPtr = Ffi.null
  _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 9), b.dev, rt, Ffi.null, Mem.addr_of(rtv))

  # 64x64 USAGE_DYNAMIC(2) B8G8R8A8_UNORM Texture2D with SRV(8) + CPU_ACCESS_WRITE(0x10000)
  mut dtd = wabi.D3d11Texture2dDesc.new(
    width: 64_u32, height: 64_u32, mip_levels: 1_u32, array_size: 1_u32,
    format: DXGI_FORMAT_B8G8R8A8_UNORM,
    sample_desc: wabi.DxgiSampleDesc.new(count: 1_u32, quality: 0_u32),
    usage: 2_u32, bind_flags: 8_u32, cpu_access_flags: 0x10000_u32, misc_flags: 0_u32
  )
  mut dtex: RawPtr = Ffi.null
  hr_dt = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 5), b.dev, Mem.addr_of(dtd), Ffi.null, Mem.addr_of(dtex))
  mut ok = false
  if hr_dt >= 0_i32 && !Ffi.null?(rtv) && !Ffi.null?(dtex)
    # Pass 1: MAP_WRITE_DISCARD (4) -> top half [0..32) Red, bottom half [32..64) Blue
    mut mapped = wabi.D3d11MappedSubresource.new(p_data: Ffi.null, row_pitch: 0_u32, depth_pitch: 0_u32)
    hr_m1 = Ffi.call_system[Int32](wc.com_vtable_fn(b.ctx, 14), b.ctx, dtex, 0_u32, 4_u32, 0_u32, Mem.addr_of(mapped))
    mut map_ok = false
    if hr_m1 >= 0_i32 && !Ffi.null?(mapped.p_data)
      rp1 = if mapped.row_pitch >= 256_u32 then mapped.row_pitch.to_i64 else 256 end
      mut y: Int64 = 0
      while y < 64
        c = if y < 32 then 0xFF00_00FF_u32 else 0xFFFF_0000_u32 end # BGRA: Red / Blue
        row_p = Ffi.ptr_add(mapped.p_data, y * rp1)
        mut x: Int64 = 0
        while x < 64
          Mem.volatile_write_u32(Ffi.ptr_add(row_p, x * 4), c)
          x += 1
        end
        y += 1
      end
      Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 15), b.ctx, dtex, 0_u32)

      # Pass 2: MAP_WRITE_NOOVERWRITE (5) -> update ONLY rows [16..32) to Green (0 GPU readbacks + dirty-row upload!)
      # If d3d11.dll rejects NOOVERWRITE on Texture2D, fall back to DISCARD rewriting identical untouched rows + green [16..32).
      mapped.p_data = Ffi.null
      hr_m2 = Ffi.call_system[Int32](wc.com_vtable_fn(b.ctx, 14), b.ctx, dtex, 0_u32, 5_u32, 0_u32, Mem.addr_of(mapped))
      if hr_m2 >= 0_i32 && !Ffi.null?(mapped.p_data)
        rp2 = if mapped.row_pitch >= 256_u32 then mapped.row_pitch.to_i64 else 256 end
        mut gy: Int64 = 16
        while gy < 32
          row_p = Ffi.ptr_add(mapped.p_data, gy * rp2)
          mut gx: Int64 = 0
          while gx < 64
            Mem.volatile_write_u32(Ffi.ptr_add(row_p, gx * 4), 0xFF00_FF00_u32) # Green
            gx += 1
          end
          gy += 1
        end
        Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 15), b.ctx, dtex, 0_u32)
        map_ok = true
      else
        mapped.p_data = Ffi.null
        hr_m2b = Ffi.call_system[Int32](wc.com_vtable_fn(b.ctx, 14), b.ctx, dtex, 0_u32, 4_u32, 0_u32, Mem.addr_of(mapped))
        if hr_m2b >= 0_i32 && !Ffi.null?(mapped.p_data)
          rp2 = if mapped.row_pitch >= 256_u32 then mapped.row_pitch.to_i64 else 256 end
          mut fy: Int64 = 0
          while fy < 64
            fc = if fy < 16 then 0xFF00_00FF_u32 elsif fy < 32 then 0xFF00_FF00_u32 else 0xFFFF_0000_u32 end
            row_p = Ffi.ptr_add(mapped.p_data, fy * rp2)
            mut fx: Int64 = 0
            while fx < 64
              Mem.volatile_write_u32(Ffi.ptr_add(row_p, fx * 4), fc)
              fx += 1
            end
            fy += 1
          end
          Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 15), b.ctx, dtex, 0_u32)
          map_ok = true
        end
      end
    end

    mut srv: RawPtr = Ffi.null
    mut ss: RawPtr = Ffi.null
    mut vs: RawPtr = Ffi.null
    mut ps: RawPtr = Ffi.null
    mut q_ev: RawPtr = Ffi.null
    mut q_dis: RawPtr = Ffi.null
    mut q_ts: RawPtr = Ffi.null
    vsb = compile_hlsl("struct VO{float4 p:SV_Position;float2 uv:TEXCOORD0;};VO VS(uint id:SV_VertexID){VO o;float2 p=float2((id==1)?3.0:-1.0,(id==2)?-3.0:1.0);o.p=float4(p,0,1);o.uv=float2(p.x*0.5+0.5,0.5-p.y*0.5);return o;}", "VS", "vs_4_0")
    psb = compile_hlsl("Texture2D t0:register(t0);SamplerState s0:register(s0);float4 PS(float4 p:SV_Position,float2 uv:TEXCOORD0):SV_Target{return t0.Sample(s0,uv);}", "PS", "ps_4_0")
    if map_ok && !Ffi.null?(vsb) && !Ffi.null?(psb)
      _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 7), b.dev, dtex, Ffi.null, Mem.addr_of(srv))
      mut sd = wabi.D3d11SamplerDesc.new(filter: 0_u32, addr_u: 3_u32, addr_v: 3_u32, addr_w: 3_u32, mip_lod_bias: 0.0_f32, max_anisotropy: 1_u32, comparison_func: 1_u32, border_r: 0.0_f32, border_g: 0.0_f32, border_b: 0.0_f32, border_a: 0.0_f32, min_lod: 0.0_f32, max_lod: 0.0_f32)
      _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 23), b.dev, Mem.addr_of(sd), Mem.addr_of(ss))
      _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 12), b.dev, Ffi.call_system[RawPtr](wc.com_vtable_fn(vsb, 3), vsb), Ffi.call_system[RawPtr](wc.com_vtable_fn(vsb, 4), vsb), Ffi.null, Mem.addr_of(vs))
      _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 15), b.dev, Ffi.call_system[RawPtr](wc.com_vtable_fn(psb, 3), psb), Ffi.call_system[RawPtr](wc.com_vtable_fn(psb, 4), psb), Ffi.null, Mem.addr_of(ps))
      mut qd_ev = D3d11QueryDesc.new(query: 0_u32, misc_flags: 0_u32)
      mut qd_ts = D3d11QueryDesc.new(query: 2_u32, misc_flags: 0_u32)
      mut qd_dis = D3d11QueryDesc.new(query: 3_u32, misc_flags: 0_u32)
      _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 24), b.dev, Mem.addr_of(qd_ev), Mem.addr_of(q_ev))
      _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 24), b.dev, Mem.addr_of(qd_dis), Mem.addr_of(q_dis))
      _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 24), b.dev, Mem.addr_of(qd_ts), Mem.addr_of(q_ts))

      if !Ffi.null?(srv) && !Ffi.null?(ss) && !Ffi.null?(vs) && !Ffi.null?(ps) && !Ffi.null?(q_ev) && !Ffi.null?(q_dis) && !Ffi.null?(q_ts)
        bind_fullscreen_rt!(b.ctx, rtv, 64_u32, 64_u32, 0.0_f32, 0.0_f32, 0.0_f32)
        mut srv_s: RawPtr = srv; mut ss_s: RawPtr = ss
        Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 11), b.ctx, vs, Ffi.null, 0_u32)
        Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 9), b.ctx, ps, Ffi.null, 0_u32)
        Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 8), b.ctx, 0_u32, 1_u32, Mem.addr_of(srv_s))
        Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 10), b.ctx, 0_u32, 1_u32, Mem.addr_of(ss_s))
        # Begin TIMESTAMP_DISJOINT -> Draw -> End TIMESTAMP -> End TIMESTAMP_DISJOINT -> End EVENT
        Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 27), b.ctx, q_dis)
        Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 13), b.ctx, 3_u32, 0_u32)
        Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 28), b.ctx, q_ts)
        Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 28), b.ctx, q_dis)
        Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 28), b.ctx, q_ev)
        mut null_s: RawPtr = Ffi.null
        Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 8), b.ctx, 0_u32, 1_u32, Mem.addr_of(null_s))

        mut ev_done: UInt32 = 0_u32
        mut dis_out = D3d11QueryDataTimestampDisjoint.new(frequency: 0_u64, disjoint: 1_u32, _pad: 0_u32)
        mut ts_out: UInt64 = 0_u64
        q_ok = poll_query_data!(b.ctx, q_ev, Mem.addr_of(ev_done), 4_u32) &&
               ev_done == 1_u32 &&
               poll_query_data!(b.ctx, q_dis, Mem.addr_of(dis_out), 16_u32) &&
               dis_out.frequency > 0_u64 && dis_out.disjoint == 0_u32 &&
               poll_query_data!(b.ctx, q_ts, Mem.addr_of(ts_out), 8_u32) &&
               ts_out > 0_u64
        if q_ok
          ok = readback_tex_bgra!(b.dev, b.ctx, rt, 64_u32, 64_u32, out_px)
        end
      end
    end
    wc.com_release(q_ts); wc.com_release(q_dis); wc.com_release(q_ev)
    wc.com_release(ps); wc.com_release(vs); wc.com_release(psb); wc.com_release(vsb)
    wc.com_release(ss); wc.com_release(srv)
  end
  wc.com_release(dtex); wc.com_release(rtv); wc.com_release(rt)
  ok
end

# 20. Fase 2.5 — DrawInstancedIndirect (DRAWINDIRECT_ARGS buffer) + Point-to-Triangle Geometry Shader (gs_5_0)
#[repr(C)]
struct D3d11InitSubres
  p_sys_mem: RawPtr
  sys_mem_pitch: UInt32
  sys_mem_slice_pitch: UInt32
end

trusted def run_d3d_indirect_gs(b: GpuBackend, out_px_ind: RawPtr, out_px_gs: RawPtr) -> Bool
  b_vsi = compile_hlsl(
    "float4 main(uint id:SV_VertexID):SV_Position{float2 p=float2((id==2)?3.0:-1.0,(id==1)?3.0:-1.0);return float4(p,0,1);}",
    "main", "vs_5_0"
  )
  b_psi = compile_hlsl("float4 main():SV_Target{return float4(0.25,0.75,0.5,1.0);}", "main", "ps_5_0")
  b_vsg = compile_hlsl("float4 main(uint id:SV_VertexID):SV_Position{return float4(0,0,0,1);}", "main", "vs_5_0")
  b_gs = compile_hlsl(
    "struct I{float4 p:SV_Position;};struct O{float4 p:SV_Position;float4 c:COLOR0;};[maxvertexcount(3)]void main(point I inp[1],inout TriangleStream<O> ts){O o;o.c=float4(0.9,0.3,0.2,1.0);o.p=float4(-1,-1,0,1);ts.Append(o);o.p=float4(-1,3,0,1);ts.Append(o);o.p=float4(3,-1,0,1);ts.Append(o);ts.RestartStrip();}",
    "main", "gs_5_0"
  )
  b_psg = compile_hlsl("float4 main(float4 p:SV_Position,float4 c:COLOR0):SV_Target{return c;}", "main", "ps_5_0")
  if Ffi.null?(b_vsi) || Ffi.null?(b_psi) || Ffi.null?(b_vsg) || Ffi.null?(b_gs) || Ffi.null?(b_psg)
    wc.com_release(b_vsi); wc.com_release(b_psi); wc.com_release(b_vsg); wc.com_release(b_gs); wc.com_release(b_psg)
    return false
  end

  mut vsi: RawPtr = Ffi.null; mut psi: RawPtr = Ffi.null
  mut vsg: RawPtr = Ffi.null; mut gs: RawPtr = Ffi.null; mut psg: RawPtr = Ffi.null
  _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 12), b.dev, Ffi.call_system[RawPtr](wc.com_vtable_fn(b_vsi, 3), b_vsi), Ffi.call_system[RawPtr](wc.com_vtable_fn(b_vsi, 4), b_vsi), Ffi.null, Mem.addr_of(vsi))
  _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 15), b.dev, Ffi.call_system[RawPtr](wc.com_vtable_fn(b_psi, 3), b_psi), Ffi.call_system[RawPtr](wc.com_vtable_fn(b_psi, 4), b_psi), Ffi.null, Mem.addr_of(psi))
  _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 12), b.dev, Ffi.call_system[RawPtr](wc.com_vtable_fn(b_vsg, 3), b_vsg), Ffi.call_system[RawPtr](wc.com_vtable_fn(b_vsg, 4), b_vsg), Ffi.null, Mem.addr_of(vsg))
  _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 13), b.dev, Ffi.call_system[RawPtr](wc.com_vtable_fn(b_gs, 3), b_gs), Ffi.call_system[RawPtr](wc.com_vtable_fn(b_gs, 4), b_gs), Ffi.null, Mem.addr_of(gs))
  _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 15), b.dev, Ffi.call_system[RawPtr](wc.com_vtable_fn(b_psg, 3), b_psg), Ffi.call_system[RawPtr](wc.com_vtable_fn(b_psg, 4), b_psg), Ffi.null, Mem.addr_of(psg))

  # Indirect args buffer: { VertexCountPerInstance=3, InstanceCount=1, StartVertexLocation=0, StartInstanceLocation=0 }
  mut ind_args: FixedArray[UInt32, 4] = FixedArray.filled(0_u32)
  ind_args[0] = 3_u32; ind_args[1] = 1_u32; ind_args[2] = 0_u32; ind_args[3] = 0_u32
  mut ind_init = D3d11InitSubres.new(p_sys_mem: Mem.addr_of(ind_args), sys_mem_pitch: 0_u32, sys_mem_slice_pitch: 0_u32)
  mut ind_desc = wabi.D3d11BufferDesc.new(
    byte_width: 16_u32, usage: 0_u32, bind_flags: 0_u32,
    cpu_access_flags: 0_u32, misc_flags: 0x10_u32, structure_byte_stride: 0_u32
  )
  mut ind_buf: RawPtr = Ffi.null
  _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 3), b.dev, Mem.addr_of(ind_desc), Mem.addr_of(ind_init), Mem.addr_of(ind_buf))

  tex0 = create_rt_tex(b.dev, 64_u32, 64_u32, 1_u32)
  tex1 = create_rt_tex(b.dev, 64_u32, 64_u32, 1_u32)
  mut rtv0: RawPtr = Ffi.null; mut rtv1: RawPtr = Ffi.null
  if !Ffi.null?(tex0)
    _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 9), b.dev, tex0, Ffi.null, Mem.addr_of(rtv0))
  end
  if !Ffi.null?(tex1)
    _ = Ffi.call_system[Int32](wc.com_vtable_fn(b.dev, 9), b.dev, tex1, Ffi.null, Mem.addr_of(rtv1))
  end

  mut ok = false
  if !Ffi.null?(vsi) && !Ffi.null?(psi) && !Ffi.null?(vsg) && !Ffi.null?(gs) && !Ffi.null?(psg) &&
     !Ffi.null?(ind_buf) && !Ffi.null?(rtv0) && !Ffi.null?(rtv1)
    # Part A: DrawInstancedIndirect onto tex0
    bind_fullscreen_rt!(b.ctx, rtv0, 64_u32, 64_u32, 0.0_f32, 0.0_f32, 0.0_f32)
    Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 11), b.ctx, vsi, Ffi.null, 0_u32)
    Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 23), b.ctx, Ffi.null, Ffi.null, 0_u32)
    Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 9), b.ctx, psi, Ffi.null, 0_u32)
    Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 40), b.ctx, ind_buf, 0_u32)

    # Part B: Point-to-Triangle Geometry Shader (gs_5_0) onto tex1
    bind_fullscreen_rt!(b.ctx, rtv1, 64_u32, 64_u32, 0.0_f32, 0.0_f32, 0.0_f32)
    Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 24), b.ctx, 1_u32) # D3D11_PRIMITIVE_TOPOLOGY_POINTLIST
    Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 11), b.ctx, vsg, Ffi.null, 0_u32)
    Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 23), b.ctx, gs, Ffi.null, 0_u32)
    Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 9), b.ctx, psg, Ffi.null, 0_u32)
    Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 13), b.ctx, 1_u32, 0_u32)
    Ffi.call_system[Void](wc.com_vtable_fn(b.ctx, 23), b.ctx, Ffi.null, Ffi.null, 0_u32)

    ok = readback_tex_bgra!(b.dev, b.ctx, tex0, 64_u32, 64_u32, out_px_ind) &&
         readback_tex_bgra!(b.dev, b.ctx, tex1, 64_u32, 64_u32, out_px_gs)
  end

  wc.com_release(rtv1); wc.com_release(rtv0); wc.com_release(tex1); wc.com_release(tex0)
  wc.com_release(ind_buf); wc.com_release(psg); wc.com_release(gs); wc.com_release(vsg); wc.com_release(psi); wc.com_release(vsi)
  wc.com_release(b_psg); wc.com_release(b_gs); wc.com_release(b_vsg); wc.com_release(b_psi); wc.com_release(b_vsi)
  ok
end

trusted def run_conformance_suite -> ConfResults
  mut res = ConfResults.new(vendor_id: 0_u32, passed: 0_u32, total: 20_u32, mask: 0_u32, pass: false)
  hel = init_backend(1_u32) # D3D_DRIVER_TYPE_HARDWARE (Helios 0x4859)
  wrp = init_backend(5_u32) # D3D_DRIVER_TYPE_WARP (Reference)
  res.vendor_id = hel.vendor_id
  h_px = alloc_zero(8192 * 4)
  w_px = alloc_zero(8192 * 4)

  if hel.ok && wrp.ok && !Ffi.null?(h_px) && !Ffi.null?(w_px)
    # 0: Buffer<uint> R8_UINT SRV (Bug E1)
    if run_d3d_buf_r8_uint(hel, h_px) && run_d3d_buf_r8_uint(wrp, w_px) &&
       compare_surfaces(h_px, w_px, 4096_u32, 0xFF00_0000_u32, 3_u32, 4000_u32, 0_u32)
      res.mask = res.mask | 1_u32; res.passed += 1_u32
    end
    # 1: Split-component o1.x/y/z SINT32 varyings (Bug E2)
    if run_d3d_split_comp(hel, h_px) && run_d3d_split_comp(wrp, w_px) &&
       compare_surfaces(h_px, w_px, 4096_u32, 0xFF00_0000_u32, 3_u32, 4000_u32, 0_u32)
      res.mask = res.mask | 2_u32; res.passed += 1_u32
    end
    # 2: Instanced R16G16_SINT + R32_SINT vertex inputs (Bug D1)
    if run_d3d_int_instanced(hel, h_px) && run_d3d_int_instanced(wrp, w_px) &&
       compare_surfaces(h_px, w_px, 4096_u32, 0xFF00_0000_u32, 3_u32, 1800_u32, 16_u32)
      res.mask = res.mask | 4_u32; res.passed += 1_u32
    end
    # 3: Dynamic A8_UNORM MAP_WRITE_DISCARD + MAP_WRITE_NOOVERWRITE (Bug D2)
    if run_d3d_a8_dynamic(hel, h_px) && run_d3d_a8_dynamic(wrp, w_px) &&
       compare_surfaces(h_px, w_px, 4096_u32, 0xFF00_0000_u32, 3_u32, 4000_u32, 0_u32)
      res.mask = res.mask | 8_u32; res.passed += 1_u32
    end
    # 4: 4x MSAA ResolveSubresource (Bug C1)
    if run_d3d_msaa4x(hel, h_px) && run_d3d_msaa4x(wrp, w_px) &&
       compare_surfaces(h_px, w_px, 4096_u32, 0xFF99_3319_u32, 12_u32, 400_u32, 64_u32)
      res.mask = res.mask | 16_u32; res.passed += 1_u32
    end
    # 5: Dual-Source SRC1_COLOR blend
    if run_d3d_dual_src(hel, h_px) && run_d3d_dual_src(wrp, w_px) &&
       compare_surfaces(h_px, w_px, 4096_u32, 0xFF33_3333_u32, 4_u32, 4000_u32, 0_u32)
      res.mask = res.mask | 32_u32; res.passed += 1_u32
    end
    # 6: Direct2D Primitives (FillRect + Alpha50 + FillEllipse + DrawBitmap)
    if run_d2d_primitives(hel, h_px) && run_d2d_primitives(wrp, w_px) &&
       compare_surfaces(h_px, w_px, 4096_u32, 0xFF1F_1414_u32, 10_u32, 1200_u32, 96_u32)
      res.mask = res.mask | 64_u32; res.passed += 1_u32
    end
    # 7: Direct2D FillOpacityMask (A8_UNORM, slot 25)
    if run_d2d_opacity_mask(hel, h_px) && run_d2d_opacity_mask(wrp, w_px) &&
       compare_surfaces(h_px, w_px, 4096_u32, 0xFF0D_0D14_u32, 8_u32, 900_u32, 32_u32)
      res.mask = res.mask | 128_u32; res.passed += 1_u32
    end
    # 8: DirectWrite DrawText GRAYSCALE (aa_mode=2)
    if run_dwrite_text(hel, 2_u32, "Buscar 123", h_px) && run_dwrite_text(wrp, 2_u32, "Buscar 123", w_px) &&
       compare_surfaces(h_px, w_px, 6144_u32, 0xFF1A_0F0F_u32, 12_u32, 150_u32, 64_u32)
      res.mask = res.mask | 256_u32; res.passed += 1_u32
    end
    # 9: DirectWrite DrawText CLEARTYPE (aa_mode=1)
    if run_dwrite_text(hel, 1_u32, "Infinibay", h_px) && run_dwrite_text(wrp, 1_u32, "Infinibay", w_px) &&
       compare_surfaces(h_px, w_px, 6144_u32, 0xFF1A_0F0F_u32, 16_u32, 150_u32, 96_u32)
      res.mask = res.mask | 512_u32; res.passed += 1_u32
    end
    # 10: DirectWrite DrawText ALIASED (aa_mode=3)
    if run_dwrite_text(hel, 3_u32, "Helios", h_px) && run_dwrite_text(wrp, 3_u32, "Helios", w_px) &&
       compare_surfaces(h_px, w_px, 6144_u32, 0xFF1A_0F0F_u32, 12_u32, 100_u32, 48_u32)
      res.mask = res.mask | 1024_u32; res.passed += 1_u32
    end
    # 11: Bug F — Direct2D 1.1 Black Text into DXGI_FORMAT_A8_UNORM RTV (Win11 XAML glyph atlas!)
    if run_d2d11_a8_rtv_black_text(hel, h_px) && run_d2d11_a8_rtv_black_text(wrp, w_px) &&
       compare_surfaces(h_px, w_px, 6144_u32, 0xFF00_0000_u32, 8_u32, 200_u32, 32_u32)
      res.mask = res.mask | 2048_u32; res.passed += 1_u32
    end
    # 12: D3D11 Depth-Stencil (D24_UNORM_S8_UINT, LESS) + ScissorRect clipping
    if run_d3d_depth_scissor(hel, h_px) && run_d3d_depth_scissor(wrp, w_px) &&
       compare_surfaces(h_px, w_px, 4096_u32, 0xFF0D_0D33_u32, 4_u32, 900_u32, 0_u32)
      res.mask = res.mask | 4096_u32; res.passed += 1_u32
    end
    # 13: D3D11 Dynamic ConstantBuffer + sRGB RTV (B8G8R8A8_UNORM_SRGB)
    if run_d3d_cb_srgb(hel, h_px) && run_d3d_cb_srgb(wrp, w_px) &&
       compare_surfaces(h_px, w_px, 4096_u32, 0xFF00_0000_u32, 4_u32, 4000_u32, 0_u32)
      res.mask = res.mask | 8192_u32; res.passed += 1_u32
    end
    # 14: Direct2D LinearGradientBrush + PushAxisAlignedClip + FillRoundedRectangle
    if run_d2d_grad_clip(hel, h_px) && run_d2d_grad_clip(wrp, w_px) &&
       compare_surfaces(h_px, w_px, 4096_u32, 0xFF0A_0A0F_u32, 10_u32, 1800_u32, 64_u32)
      res.mask = res.mask | 16384_u32; res.passed += 1_u32
    end
    # 15: Bug G1 — Guest D3D11 Clear+Flush SHM RPC latency (< 5 ms avg)
    if run_d3d_rpc_pacing(hel)
      res.mask = res.mask | 32768_u32; res.passed += 1_u32
    end
    # 16: Fase 2.1 — MRT (2 simultaneous RTVs) + IndependentBlendEnable (RT0 alpha blend, RT1 write mask 0x5)
    h_px1 = Ffi.ptr_add(h_px, 16384)
    w_px1 = Ffi.ptr_add(w_px, 16384)
    if run_d3d_mrt_indep_blend(hel, h_px, h_px1) && run_d3d_mrt_indep_blend(wrp, w_px, w_px1) &&
       compare_surfaces(h_px, w_px, 4096_u32, 0xFF33_6699_u32, 4_u32, 4000_u32, 0_u32) &&
       compare_surfaces(h_px1, w_px1, 4096_u32, 0xFFCC_3319_u32, 4_u32, 4000_u32, 0_u32)
      res.mask = res.mask | 65536_u32; res.passed += 1_u32
    end
    # 17: Fase 2.2 — Compute Shader (RWByteAddressBuffer UAV) + GenerateMips (64x64 -> mip1 32x32 & mip3 8x8)
    h_uav = h_px
    w_uav = w_px
    h_mip1 = Ffi.ptr_add(h_px, 512)
    w_mip1 = Ffi.ptr_add(w_px, 512)
    h_mip3 = Ffi.ptr_add(h_px, 512 + 4096)
    w_mip3 = Ffi.ptr_add(w_px, 512 + 4096)
    if run_d3d_cs_uav_mips(hel, h_uav, h_mip1, h_mip3) && run_d3d_cs_uav_mips(wrp, w_uav, w_mip1, w_mip3) &&
       compare_u32_exact(h_uav, w_uav, 32_u32) &&
       compare_surfaces(h_mip1, w_mip1, 1024_u32, 0xFF00_0000_u32, 4_u32, 1000_u32, 0_u32) &&
       compare_surfaces(h_mip3, w_mip3, 64_u32, 0xFF00_0000_u32, 4_u32, 60_u32, 0_u32)
      res.mask = res.mask | 131072_u32; res.passed += 1_u32
    end
    # 18: Fase 2.3 + Fase 2.4 — Dynamic Texture2D shadow/dirty-row upload + EVENT/TIMESTAMP_DISJOINT/TIMESTAMP Queries
    if run_d3d_query_dyn_tex2d(hel, h_px) && run_d3d_query_dyn_tex2d(wrp, w_px) &&
       compare_surfaces(h_px, w_px, 4096_u32, 0xFF00_0000_u32, 3_u32, 4000_u32, 0_u32)
      res.mask = res.mask | 262144_u32; res.passed += 1_u32
    end
    # 19: Fase 2.5 — DrawInstancedIndirect (DRAWINDIRECT_ARGS) + Point-to-Triangle Geometry Shader (gs_5_0)
    if run_d3d_indirect_gs(hel, h_px, h_px1) && run_d3d_indirect_gs(wrp, w_px, w_px1) &&
       compare_surfaces(h_px, w_px, 4096_u32, 0xFF00_0000_u32, 3_u32, 4000_u32, 0_u32) &&
       compare_surfaces(h_px1, w_px1, 4096_u32, 0xFF00_0000_u32, 3_u32, 4000_u32, 0_u32)
      res.mask = res.mask | 524288_u32; res.passed += 1_u32
    end
  end

  free_mem(w_px); free_mem(h_px)
  destroy_backend!(wrp); destroy_backend!(hel)
  res.pass = val.is_helios_hardware_adapter?(res.vendor_id) && res.passed == res.total
  res
end

#[export("mainCRTStartup", cc: "c")]
pub def main_crt_startup
  trusted(reason: "freestanding Windows D3D11/Direct2D/DirectWrite Helios-vs-WARP conformance entrypoint") do
    r = run_conformance_suite()
    mut jb = val.JsonBuf.create()
    jb.push_str!("{\"test\":\"d3d11_d2d_dwrite\",\"arch\":")
    jb.push_json_quoted!(wc.arch_str())
    jb.push_str!(",\"pass\":"); jb.push_bool!(r.pass)
    jb.push_str!(",\"vid\":"); jb.push_hex32_quoted!(r.vendor_id)
    jb.push_str!(",\"passed\":"); jb.push_u64!(r.passed.to_u64)
    jb.push_str!(",\"total\":"); jb.push_u64!(r.total.to_u64)
    jb.push_str!(",\"mask\":"); jb.push_hex32_quoted!(r.mask)
    jb.push_str!(",\"d3d_buf\":"); jb.push_bool!((r.mask & 1_u32) != 0_u32)
    jb.push_str!(",\"d3d_split\":"); jb.push_bool!((r.mask & 2_u32) != 0_u32)
    jb.push_str!(",\"d3d_int\":"); jb.push_bool!((r.mask & 4_u32) != 0_u32)
    jb.push_str!(",\"d3d_a8\":"); jb.push_bool!((r.mask & 8_u32) != 0_u32)
    jb.push_str!(",\"d3d_msaa\":"); jb.push_bool!((r.mask & 16_u32) != 0_u32)
    jb.push_str!(",\"d3d_dual\":"); jb.push_bool!((r.mask & 32_u32) != 0_u32)
    jb.push_str!(",\"d2d_prim\":"); jb.push_bool!((r.mask & 64_u32) != 0_u32)
    jb.push_str!(",\"d2d_opmask\":"); jb.push_bool!((r.mask & 128_u32) != 0_u32)
    jb.push_str!(",\"dw_gray\":"); jb.push_bool!((r.mask & 256_u32) != 0_u32)
    jb.push_str!(",\"dw_ct\":"); jb.push_bool!((r.mask & 512_u32) != 0_u32)
    jb.push_str!(",\"dw_alias\":"); jb.push_bool!((r.mask & 1024_u32) != 0_u32)
    jb.push_str!(",\"d2d_a8_rtv\":"); jb.push_bool!((r.mask & 2048_u32) != 0_u32)
    jb.push_str!(",\"d3d_depth_scissor\":"); jb.push_bool!((r.mask & 4096_u32) != 0_u32)
    jb.push_str!(",\"d3d_cb_srgb\":"); jb.push_bool!((r.mask & 8192_u32) != 0_u32)
    jb.push_str!(",\"d2d_grad_clip\":"); jb.push_bool!((r.mask & 16384_u32) != 0_u32)
    jb.push_str!(",\"d3d_rpc_pacing\":"); jb.push_bool!((r.mask & 32768_u32) != 0_u32)
    jb.push_str!(",\"d3d_mrt_indep_blend\":"); jb.push_bool!((r.mask & 65536_u32) != 0_u32)
    jb.push_str!(",\"d3d_cs_uav_mips\":"); jb.push_bool!((r.mask & 131072_u32) != 0_u32)
    jb.push_str!(",\"d3d_query_dyn_tex2d\":"); jb.push_bool!((r.mask & 262144_u32) != 0_u32)
    jb.push_str!(",\"d3d_indirect_gs\":"); jb.push_bool!((r.mask & 524288_u32) != 0_u32)
    jb.push_byte!(125_u8)
    wc.exit_with_json(r.pass, Mem.addr_of(jb.data), jb.len.to_u32)
  end
end

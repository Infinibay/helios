# WDDM Guest Tests — Pure-Demantoid D3D12 FL 12_0 Validation Binary (`test_d3d12{,_32}.exe`)
# Owns:    DXGI adapter selection (VendorId==0x4859, !=0x1414), D3D12CreateDevice(FL 12_0),
#          CheckFeatureSupport (ResourceBindingTier>=2, ResourceHeapTier>=2), command queue/
#          allocator/list + fence, clear + copy to readback + SetEventOnCompletion + JSON exit.
# Failure: Records failing stage & HRESULT in JSON output and exits 1 without crashing.

module WddmGuestTestD3d12
freestanding

import validation as val
import win_dxgi_d3d_abi as wabi
import win_common as wc

extern_spec("dxgi", link: "dxgi", allocator: :none, cc: :system)
  def create_dxgi_factory1(borrows riid: RawPtr, borrows_mut pp_fac: RawPtr) -> Int32 as "CreateDXGIFactory1"
end

extern_spec("d3d12", link: "d3d12", allocator: :none, cc: :system)
  def d3d12_create_device(
    borrows p_adapter: RawPtr,
    min_fl: UInt32,
    borrows riid: RawPtr,
    borrows_mut pp_dev: RawPtr
  ) -> Int32 as "D3D12CreateDevice"
  def d3d12_serialize_root_signature(
    borrows p_root_sig: RawPtr,
    version: UInt32,
    borrows_mut pp_blob: RawPtr,
    borrows_mut pp_err: RawPtr
  ) -> Int32 as "D3D12SerializeRootSignature"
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
def d3d12_test_panic(_msg: StrView, _file: StrView, _line: Int32) -> Never
  _ = trusted(reason: "freestanding console exit on panic") do
    wc.kernel32.exit_process(2_u32)
    0_i32
  end
  while true
  end
end

struct D3d12RunState
  pass: Bool
  vendor_id: UInt32
  device_id: UInt32
  feature_level: UInt32
  binding_tier: UInt32
  heap_tier: UInt32
  fence_val: UInt64
  readback_rgba: UInt32
  grad_r: UInt32
  grad_g: UInt32
  grad_b: UInt32
  grad_c: UInt32
  pso_grad_ok: Bool
  last_hr: UInt32
end

trusted def compile_d3d12_hlsl(src: StrView, entry: StrView, target: StrView) -> RawPtr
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

trusted def create_empty_root_sig(dev: RawPtr) -> RawPtr
  mut rs_desc = wabi.D3d12RootSignatureDesc.new(
    num_parameters: 0_u32, p_parameters: Ffi.null,
    num_static_samplers: 0_u32, p_static_samplers: Ffi.null, flags: 0_u32
  )
  mut blob: RawPtr = Ffi.null
  mut err: RawPtr = Ffi.null
  hr_ser = d3d12.d3d12_serialize_root_signature(Mem.addr_of(rs_desc), 1_u32, Mem.addr_of(blob), Mem.addr_of(err))
  wc.com_release(err)
  if hr_ser < 0_i32 || Ffi.null?(blob)
    wc.com_release(blob)
    return Ffi.null
  end
  bptr = Ffi.call_system[RawPtr](wc.com_vtable_fn(blob, 3), blob)
  bsz = Ffi.call_system[RawPtr](wc.com_vtable_fn(blob, 4), blob)
  mut iid_rs = wabi.iid_id3d12_root_signature()
  mut rs: RawPtr = Ffi.null
  hr_rs = Ffi.call_system[Int32](wc.com_vtable_fn(dev, 16), dev, 0_u32, bptr, bsz, Mem.addr_of(iid_rs), Mem.addr_of(rs))
  wc.com_release(blob)
  if hr_rs < 0_i32
    wc.com_release(rs)
    Ffi.null
  else
    rs
  end
end

trusted def create_gradient_pso(dev: RawPtr, root_sig: RawPtr) -> RawPtr
  hlsl: StrView = "struct VO{float4 p:SV_POSITION;float4 c:COLOR;};VO VSMain(uint id:SV_VertexID){VO o;o.p=(id==0)?float4(0,0.8,0,1):((id==1)?float4(0.8,-0.8,0,1):float4(-0.8,-0.8,0,1));o.c=(id==0)?float4(1,0,0,1):((id==1)?float4(0,1,0,1):float4(0,0,1,1));return o;}float4 PSMain(VO i):SV_TARGET{return i.c;}"
  vs_blob = compile_d3d12_hlsl(hlsl, "VSMain", "vs_5_0")
  ps_blob = compile_d3d12_hlsl(hlsl, "PSMain", "ps_5_0")
  if Ffi.null?(vs_blob) || Ffi.null?(ps_blob)
    wc.com_release(ps_blob)
    wc.com_release(vs_blob)
    return Ffi.null
  end
  vs_ptr = Ffi.call_system[RawPtr](wc.com_vtable_fn(vs_blob, 3), vs_blob)
  vs_sz = Ffi.call_system[RawPtr](wc.com_vtable_fn(vs_blob, 4), vs_blob)
  ps_ptr = Ffi.call_system[RawPtr](wc.com_vtable_fn(ps_blob, 3), ps_blob)
  ps_sz = Ffi.call_system[RawPtr](wc.com_vtable_fn(ps_blob, 4), ps_blob)

  # Exact D3D12_GRAPHICS_PIPELINE_STATE_DESC offsets (verified against MinGW d3d12.h: 656B x64 / 572B x86)
  mut pso_buf: FixedArray[UInt8, 656] = FixedArray.filled(0_u8)
  base = Mem.addr_of(pso_buf)
  is64 = Mem.size_of[RawPtr]() == 8_u64
  wc.write_ptr_at!(Ffi.ptr_add(base, 0), root_sig)
  wc.write_ptr_at!(Ffi.ptr_add(base, if is64 then 8 else 4 end), vs_ptr)
  wc.write_ptr_at!(Ffi.ptr_add(base, if is64 then 16 else 8 end), vs_sz)
  wc.write_ptr_at!(Ffi.ptr_add(base, if is64 then 24 else 12 end), ps_ptr)
  wc.write_ptr_at!(Ffi.ptr_add(base, if is64 then 32 else 16 end), ps_sz)
  Mem.volatile_write_u8(Ffi.ptr_add(base, if is64 then 164 else 108 end), 0x0F_u8)
  Mem.volatile_write_u32(Ffi.ptr_add(base, if is64 then 448 else 392 end), 0xFFFF_FFFF_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(base, if is64 then 452 else 396 end), 3_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(base, if is64 then 456 else 400 end), 1_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(base, if is64 then 476 else 420 end), 1_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(base, if is64 then 572 else 504 end), 3_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(base, if is64 then 576 else 508 end), 1_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(base, if is64 then 580 else 512 end), 28_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(base, if is64 then 616 else 548 end), 1_u32)

  mut iid_pso = wabi.iid_id3d12_pipeline_state()
  mut pso: RawPtr = Ffi.null
  hr = Ffi.call_system[Int32](wc.com_vtable_fn(dev, 10), dev, base, Mem.addr_of(iid_pso), Mem.addr_of(pso))
  wc.com_release(ps_blob)
  wc.com_release(vs_blob)
  if hr < 0_i32
    wc.com_release(pso)
    Ffi.null
  else
    pso
  end
end

trusted def find_helios_adapter(factory: RawPtr, out_vid: RawPtr, out_did: RawPtr) -> RawPtr
  mut idx: UInt32 = 0_u32
  while idx < 16_u32
    mut adp: RawPtr = Ffi.null
    hr = Ffi.call_system[Int32](wc.com_vtable_fn(factory, 12), factory, idx, Mem.addr_of(adp))
    break if hr < 0_i32 || Ffi.null?(adp)
    mut desc = wabi.DxgiAdapterDesc1.new(
      description: FixedArray.filled(0_u16), vendor_id: 0_u32, device_id: 0_u32, sub_sys_id: 0_u32, revision: 0_u32,
      dedicated_video_memory: Ffi.null, dedicated_system_memory: Ffi.null, shared_system_memory: Ffi.null,
      adapter_luid: wabi.WinLuid.new(low_part: 0_u32, high_part: 0_i32), flags: 0_u32
    )
    if Ffi.call_system[Int32](wc.com_vtable_fn(adp, 10), adp, Mem.addr_of(desc)) >= 0_i32
      if val.is_helios_hardware_adapter?(desc.vendor_id)
        Mem.volatile_write_u32(out_vid, desc.vendor_id)
        Mem.volatile_write_u32(out_did, desc.device_id)
        return adp
      end
    end
    wc.com_release(adp)
    idx += 1_u32
  end
  Ffi.null
end

trusted def record_and_submit_clear_copy!(
  dev: RawPtr,
  queue: RawPtr,
  cmd_list: RawPtr,
  rtv_heap: RawPtr,
  fence: RawPtr,
  rt_res: RawPtr,
  rb_res: RawPtr,
  root_sig: RawPtr,
  pso: RawPtr,
  st: D3d12RunState
) -> D3d12RunState
  mut res = st
  # GetCPUDescriptorHandleForHeapStart uses hidden 2nd sret out-pointer in Windows C COM ABI!
  mut rtv_cpu: RawPtr = Ffi.null
  Ffi.call_system[Void](wc.com_vtable_fn(rtv_heap, 9), rtv_heap, Mem.addr_of(rtv_cpu))
  Ffi.call_system[Void](wc.com_vtable_fn(dev, 20), dev, rt_res, Ffi.null, rtv_cpu)

  mut b1 = wabi.D3d12ResourceTransitionBarrier.new(
    barrier_type: 0_u32, flags: 0_u32, p_resource: rt_res, subresource: 0_u32, state_before: 0_u32, state_after: 4_u32
  )
  Ffi.call_system[Void](wc.com_vtable_fn(cmd_list, 26), cmd_list, 1_u32, Mem.addr_of(b1))

  mut clr: FixedArray[UInt32, 4] = FixedArray.filled(0_u32)
  clr[0] = 0x3E80_8081_u32
  clr[1] = 0x3F00_8081_u32
  clr[2] = 0x3F40_C0C1_u32
  clr[3] = 0x3F80_0000_u32
  Ffi.call_system[Void](wc.com_vtable_fn(cmd_list, 48), cmd_list, rtv_cpu, Mem.addr_of(clr), 0_u32, Ffi.null)

  if !Ffi.null?(root_sig) && !Ffi.null?(pso)
    mut vp = wabi.D3d11Viewport.new(
      top_left_x: 0.0_f32, top_left_y: 0.0_f32, width: 64.0_f32, height: 64.0_f32,
      min_depth: 0.0_f32, max_depth: 1.0_f32
    )
    mut sc = wabi.WinRect.new(left: 0_i32, top: 0_i32, right: 64_i32, bottom: 64_i32)
    Ffi.call_system[Void](wc.com_vtable_fn(cmd_list, 25), cmd_list, pso)
    Ffi.call_system[Void](wc.com_vtable_fn(cmd_list, 30), cmd_list, root_sig)
    Ffi.call_system[Void](wc.com_vtable_fn(cmd_list, 21), cmd_list, 1_u32, Mem.addr_of(vp))
    Ffi.call_system[Void](wc.com_vtable_fn(cmd_list, 22), cmd_list, 1_u32, Mem.addr_of(sc))
    Ffi.call_system[Void](wc.com_vtable_fn(cmd_list, 46), cmd_list, 1_u32, Mem.addr_of(rtv_cpu), 0_i32, Ffi.null)
    Ffi.call_system[Void](wc.com_vtable_fn(cmd_list, 20), cmd_list, 4_u32)
    Ffi.call_system[Void](wc.com_vtable_fn(cmd_list, 12), cmd_list, 3_u32, 1_u32, 0_u32, 0_u32)
  end

  mut b2 = wabi.D3d12ResourceTransitionBarrier.new(
    barrier_type: 0_u32, flags: 0_u32, p_resource: rt_res, subresource: 0_u32, state_before: 4_u32, state_after: 0x800_u32
  )
  Ffi.call_system[Void](wc.com_vtable_fn(cmd_list, 26), cmd_list, 1_u32, Mem.addr_of(b2))

  mut dst_loc = wabi.D3d12TextureCopyLocationPlaced.new(
    p_resource: rb_res, loc_type: 1_u32, offset: 0_u64, format: 28_u32,
    width: 64_u32, height: 64_u32, depth: 1_u32, row_pitch: 256_u32
  )
  mut src_loc = wabi.D3d12TextureCopyLocationPlaced.new(
    p_resource: rt_res, loc_type: 0_u32, offset: 0_u64, format: 0_u32,
    width: 0_u32, height: 0_u32, depth: 0_u32, row_pitch: 0_u32
  )
  Ffi.call_system[Void](wc.com_vtable_fn(cmd_list, 16), cmd_list, Mem.addr_of(dst_loc), 0_u32, 0_u32, 0_u32, Mem.addr_of(src_loc), Ffi.null)

  hr_close = Ffi.call_system[Int32](wc.com_vtable_fn(cmd_list, 9), cmd_list)
  if hr_close < 0_i32
    res.last_hr = hr_close.to_u32
    return res
  end
  mut list_slot: RawPtr = cmd_list
  Ffi.call_system[Void](wc.com_vtable_fn(queue, 10), queue, 1_u32, Mem.addr_of(list_slot))
  hr_sig = Ffi.call_system[Int32](wc.com_vtable_fn(queue, 14), queue, fence, 1_u64)
  h_ev = wc.kernel32.create_event_a(Ffi.null, 0_i32, 0_i32, Ffi.null)
  if hr_sig >= 0_i32 && !Ffi.null?(h_ev)
    if Ffi.call_system[Int32](wc.com_vtable_fn(fence, 9), fence, 1_u64, h_ev) >= 0_i32
      _ = wc.kernel32.wait_for_single_object(h_ev, 5000_u32)
    end
    _ = wc.kernel32.close_handle(h_ev)
  end
  res.fence_val = Ffi.call_system[UInt64](wc.com_vtable_fn(fence, 8), fence)

  mut rng = wabi.D3d12Range.new(begin_ptr: Ffi.null, end_ptr: Ffi.ptr_add(Ffi.null, 16384))
  mut mapped: RawPtr = Ffi.null
  hr_map = Ffi.call_system[Int32](wc.com_vtable_fn(rb_res, 8), rb_res, 0_u32, Mem.addr_of(rng), Mem.addr_of(mapped))
  if hr_map >= 0_i32 && !Ffi.null?(mapped)
    res.readback_rgba = Mem.volatile_read_u32(mapped)
    res.grad_r = Mem.volatile_read_u32(Ffi.ptr_add(mapped, 12 * 256 + 32 * 4))
    res.grad_g = Mem.volatile_read_u32(Ffi.ptr_add(mapped, 52 * 256 + 50 * 4))
    res.grad_b = Mem.volatile_read_u32(Ffi.ptr_add(mapped, 52 * 256 + 14 * 4))
    res.grad_c = Mem.volatile_read_u32(Ffi.ptr_add(mapped, 40 * 256 + 32 * 4))
    res.pso_grad_ok = !Ffi.null?(root_sig) &&
      !Ffi.null?(pso) &&
      val.gradient_samples_valid?(res.grad_r, res.grad_g, res.grad_b, res.grad_c)
    mut zero_rng = wabi.D3d12Range.new(begin_ptr: Ffi.null, end_ptr: Ffi.null)
    Ffi.call_system[Void](wc.com_vtable_fn(rb_res, 9), rb_res, 0_u32, Mem.addr_of(zero_rng))
  else
    res.last_hr = hr_map.to_u32
  end
  res
end

trusted def execute_clear_copy_fence!(dev: RawPtr, st: D3d12RunState) -> D3d12RunState
  mut res = st
  mut q_desc = wabi.D3d12CommandQueueDesc.new(cmd_type: 0_u32, priority: 0_i32, flags: 0_u32, node_mask: 0_u32)
  mut iid_q = wabi.iid_id3d12_command_queue()
  mut queue: RawPtr = Ffi.null
  hr_q = Ffi.call_system[Int32](wc.com_vtable_fn(dev, 8), dev, Mem.addr_of(q_desc), Mem.addr_of(iid_q), Mem.addr_of(queue))

  mut iid_ca = wabi.iid_id3d12_command_allocator()
  mut alloc: RawPtr = Ffi.null
  hr_ca = Ffi.call_system[Int32](wc.com_vtable_fn(dev, 9), dev, 0_u32, Mem.addr_of(iid_ca), Mem.addr_of(alloc))

  mut iid_cl = wabi.iid_id3d12_graphics_command_list()
  mut cmd_list: RawPtr = Ffi.null
  hr_cl = if !Ffi.null?(alloc)
    Ffi.call_system[Int32](wc.com_vtable_fn(dev, 12), dev, 0_u32, 0_u32, alloc, Ffi.null, Mem.addr_of(iid_cl), Mem.addr_of(cmd_list))
  else
    -1_i32
  end

  mut dh_desc = wabi.D3d12DescriptorHeapDesc.new(heap_type: 2_u32, num_descriptors: 1_u32, flags: 0_u32, node_mask: 0_u32)
  mut iid_dh = wabi.iid_id3d12_descriptor_heap()
  mut rtv_heap: RawPtr = Ffi.null
  hr_dh = Ffi.call_system[Int32](wc.com_vtable_fn(dev, 14), dev, Mem.addr_of(dh_desc), Mem.addr_of(iid_dh), Mem.addr_of(rtv_heap))

  mut iid_f = wabi.iid_id3d12_fence()
  mut fence: RawPtr = Ffi.null
  hr_f = Ffi.call_system[Int32](wc.com_vtable_fn(dev, 36), dev, 0_u64, 0_u32, Mem.addr_of(iid_f), Mem.addr_of(fence))

  if hr_q < 0_i32 || hr_ca < 0_i32 || hr_cl < 0_i32 || hr_dh < 0_i32 || hr_f < 0_i32
    res.last_hr = if hr_q < 0_i32 then hr_q.to_u32 elsif hr_ca < 0_i32 then hr_ca.to_u32 elsif hr_cl < 0_i32 then hr_cl.to_u32 elsif hr_dh < 0_i32 then hr_dh.to_u32 else hr_f.to_u32 end
    wc.com_release(fence)
    wc.com_release(rtv_heap)
    wc.com_release(cmd_list)
    wc.com_release(alloc)
    wc.com_release(queue)
    return res
  end

  mut hp_def = wabi.D3d12HeapProperties.new(heap_type: 1_u32, cpu_page_property: 0_u32, memory_pool_preference: 0_u32, creation_node_mask: 1_u32, visible_node_mask: 1_u32)
  mut rt_desc = wabi.D3d12ResourceDesc.new(
    dimension: 3_u32, alignment: 0_u64, width: 64_u64, height: 64_u32,
    depth_or_array_size: 1_u16, mip_levels: 1_u16, format: 28_u32,
    sample_desc: wabi.DxgiSampleDesc.new(count: 1_u32, quality: 0_u32), layout: 0_u32, flags: 1_u32
  )
  mut iid_res = wabi.iid_id3d12_resource()
  mut rt_res: RawPtr = Ffi.null
  hr_rt = Ffi.call_system[Int32](wc.com_vtable_fn(dev, 27), dev, Mem.addr_of(hp_def), 0_u32, Mem.addr_of(rt_desc), 0_u32, Ffi.null, Mem.addr_of(iid_res), Mem.addr_of(rt_res))

  mut hp_rb = wabi.D3d12HeapProperties.new(heap_type: 3_u32, cpu_page_property: 0_u32, memory_pool_preference: 0_u32, creation_node_mask: 1_u32, visible_node_mask: 1_u32)
  mut rb_desc = wabi.D3d12ResourceDesc.new(
    dimension: 1_u32, alignment: 0_u64, width: 16384_u64, height: 1_u32,
    depth_or_array_size: 1_u16, mip_levels: 1_u16, format: 0_u32,
    sample_desc: wabi.DxgiSampleDesc.new(count: 1_u32, quality: 0_u32), layout: 1_u32, flags: 0_u32
  )
  mut rb_res: RawPtr = Ffi.null
  hr_rb = Ffi.call_system[Int32](wc.com_vtable_fn(dev, 27), dev, Mem.addr_of(hp_rb), 0_u32, Mem.addr_of(rb_desc), 0x400_u32, Ffi.null, Mem.addr_of(iid_res), Mem.addr_of(rb_res))

  if hr_rt >= 0_i32 && hr_rb >= 0_i32 && !Ffi.null?(rt_res) && !Ffi.null?(rb_res)
    root_sig = create_empty_root_sig(dev)
    pso = if !Ffi.null?(root_sig) then create_gradient_pso(dev, root_sig) else Ffi.null end
    res = record_and_submit_clear_copy!(dev, queue, cmd_list, rtv_heap, fence, rt_res, rb_res, root_sig, pso, res)
    wc.com_release(pso)
    wc.com_release(root_sig)
  else
    res.last_hr = if hr_rt < 0_i32 then hr_rt.to_u32 else hr_rb.to_u32 end
  end

  wc.com_release(rb_res)
  wc.com_release(rt_res)
  wc.com_release(fence)
  wc.com_release(rtv_heap)
  wc.com_release(cmd_list)
  wc.com_release(alloc)
  wc.com_release(queue)
  res
end

trusted def run_d3d12_suite -> D3d12RunState
  mut st = D3d12RunState.new(
    pass: false, vendor_id: 0_u32, device_id: 0_u32, feature_level: 0_u32,
    binding_tier: 0_u32, heap_tier: 0_u32, fence_val: 0_u64, readback_rgba: 0_u32,
    grad_r: 0_u32, grad_g: 0_u32, grad_b: 0_u32, grad_c: 0_u32, pso_grad_ok: false, last_hr: 0_u32
  )
  mut iid_fac = wabi.iid_idxgi_factory1()
  mut factory: RawPtr = Ffi.null
  hr_fac = dxgi.create_dxgi_factory1(Mem.addr_of(iid_fac), Mem.addr_of(factory))
  if hr_fac < 0_i32 || Ffi.null?(factory)
    st.last_hr = hr_fac.to_u32
    return st
  end

  mut vid: UInt32 = 0_u32
  mut did: UInt32 = 0_u32
  adapter = find_helios_adapter(factory, Mem.addr_of(vid), Mem.addr_of(did))
  st.vendor_id = vid
  st.device_id = did
  if Ffi.null?(adapter)
    st.last_hr = 0x887A_0002_u32  # DXGI_ERROR_NOT_FOUND
    wc.com_release(factory)
    return st
  end

  mut iid_dev = wabi.iid_id3d12_device()
  mut dev: RawPtr = Ffi.null
  hr_dev = d3d12.d3d12_create_device(adapter, val.D3D_FEATURE_LEVEL_12_0, Mem.addr_of(iid_dev), Mem.addr_of(dev))
  if hr_dev < 0_i32 || Ffi.null?(dev)
    st.last_hr = hr_dev.to_u32
    wc.com_release(adapter)
    wc.com_release(factory)
    return st
  end
  st.feature_level = val.D3D_FEATURE_LEVEL_12_0

  # CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS = 0)
  mut opts = wabi.D3d12FeatureDataOptions.new(words: FixedArray.filled(0_u32))
  hr_opt = Ffi.call_system[Int32](wc.com_vtable_fn(dev, 13), dev, 0_u32, Mem.addr_of(opts), 60_u32)
  if hr_opt >= 0_i32
    st.binding_tier = opts.words[4]
    st.heap_tier = opts.words[14]
  else
    st.last_hr = hr_opt.to_u32
  end

  st = execute_clear_copy_fence!(dev, st)

  wc.com_release(dev)
  wc.com_release(adapter)
  wc.com_release(factory)

  st.pass = val.is_helios_hardware_adapter?(st.vendor_id) &&
    val.d3d12_caps_ok?(st.feature_level, st.binding_tier, st.heap_tier) &&
    st.fence_val >= 1_u64 &&
    val.rgba_pixel_matches?(st.readback_rgba, val.D3D12_CLEAR_RGBA, val.RGBA_CHANNEL_TOLERANCE) &&
    st.pso_grad_ok
  st
end

#[export("mainCRTStartup", cc: "c")]
pub def main_crt_startup
  trusted(reason: "freestanding Windows console D3D12 test entrypoint") do
    st = run_d3d12_suite()
    mut jb = val.JsonBuf.create()
    jb.push_str!("{\"test\":\"d3d12\",\"arch\":")
    jb.push_json_quoted!(wc.arch_str())
    jb.push_str!(",\"pass\":")
    jb.push_bool!(st.pass)
    jb.push_str!(",\"vendor_id\":")
    jb.push_hex32_quoted!(st.vendor_id)
    jb.push_str!(",\"device_id\":")
    jb.push_hex32_quoted!(st.device_id)
    jb.push_str!(",\"feature_level\":")
    jb.push_hex32_quoted!(st.feature_level)
    jb.push_str!(",\"binding_tier\":")
    jb.push_u64!(st.binding_tier.to_u64)
    jb.push_str!(",\"heap_tier\":")
    jb.push_u64!(st.heap_tier.to_u64)
    jb.push_str!(",\"fence_val\":")
    jb.push_u64!(st.fence_val)
    jb.push_str!(",\"readback_rgba\":")
    jb.push_hex32_quoted!(st.readback_rgba)
    jb.push_str!(",\"grad_r\":")
    jb.push_hex32_quoted!(st.grad_r)
    jb.push_str!(",\"grad_g\":")
    jb.push_hex32_quoted!(st.grad_g)
    jb.push_str!(",\"grad_b\":")
    jb.push_hex32_quoted!(st.grad_b)
    jb.push_str!(",\"grad_c\":")
    jb.push_hex32_quoted!(st.grad_c)
    jb.push_str!(",\"pso_grad_ok\":")
    jb.push_bool!(st.pso_grad_ok)
    jb.push_str!(",\"last_hr\":")
    jb.push_hex32_quoted!(st.last_hr)
    jb.push_byte!(125_u8)
    wc.exit_with_json(st.pass, Mem.addr_of(jb.data), jb.len.to_u32)
  end
end

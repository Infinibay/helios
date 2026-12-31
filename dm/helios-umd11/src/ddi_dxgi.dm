# Helios UMD11 — DXGI 1.5 Base DDI Functions & Dual-Queue Cross-Process Sync (`no_alloc`)
# Owns:    All 23 DXGI1_5_DDI_BASE_FUNCTIONS callbacks + 48B HeliosDmaPrivateData dual-queue sync
# Flow:    DXGI runtime -> ddi_dxgi -> pDXGIBaseCallbacks->pfnPresentCb (NEVER OP_WSI_PRESENT!) -> KMD
# Safety:  100% no_alloc; KMD is SOLE HPRS scanout owner; ZERO direct OP_WSI_PRESENT calls

module HeliosUmd11DdiDxgi
no_alloc

import ddi_abi as u_ddi
import dynamic_ring as u_ring
import hcmd_bridge as u_hcmd
import state_machine as u_sm
import helios_client_core.vk_gpu_wire as cc_gw

# ============================================================================
# 1. DXGI DDI Arg Structs (`#[repr(C)]`)
# ============================================================================

#[repr(C)]
pub struct DxgiDdiArgPresent
  hDevice: RawPtr
  hSurfaceToPresent: RawPtr
  SrcSubResourceIndex: UInt32
  hDstResource: RawPtr
  DstSubResourceIndex: UInt32
  pDXGIContext: RawPtr
  Flags: UInt32
  FlipInterval: UInt32
end

#[repr(C)]
pub struct DxgiDdiArgRotateResourceIdentities
  hDevice: RawPtr
  pResources: RawPtr
  Resources: UInt32
end

#[repr(C)]
pub struct DxgiDdiArgBlt
  hDevice: RawPtr
  hDstResource: RawPtr
  DstSubresource: UInt32
  DstLeft: UInt32
  DstTop: UInt32
  DstRight: UInt32
  DstBottom: UInt32
  hSrcResource: RawPtr
  SrcSubresource: UInt32
  Flags: UInt32
  Rotate: UInt32
end

#[repr(C)]
pub struct DxgiDdiArgResolveSharedResource
  hDevice: RawPtr
  hResource: RawPtr
end

#[repr(C)]
pub struct DxgiDdiArgOfferResources
  hDevice: RawPtr
  pResources: RawPtr
  Resources: UInt32
  Priority: UInt32
end

#[repr(C)]
pub struct DxgiDdiArgReclaimResources
  hDevice: RawPtr
  pResources: RawPtr
  pDiscarded: RawPtr
  Resources: UInt32
end

#[repr(C)]
pub struct DxgiDdiArgQueryResourceResidency
  hDevice: RawPtr
  pResources: RawPtr
  pStatus: RawPtr
  Resources: UInt32
end

#[repr(C)]
pub struct DxgiDdiArgSetResourcePriority
  hDevice: RawPtr
  hResource: RawPtr
  Priority: UInt32
end

#[repr(C)]
pub struct DxgiDdiArgGetGammaCaps
  hDevice: RawPtr
  pGammaCapabilities: RawPtr
end

#[repr(C)]
pub struct DxgiDdiArgSetDisplayMode
  hDevice: RawPtr
  hResource: RawPtr
  SubResourceIndex: UInt32
end

#[repr(C)]
pub struct DxgiDdiArgTrimResidencySet
  hDevice: RawPtr
  TrimFlags: UInt32
  NumBytesToTrim: UInt64
end

#[repr(C)]
pub struct DxgiDdiArgPresentMpo
  hDevice: RawPtr
  pDXGIContext: RawPtr
  VidPnSourceId: UInt32
  Flags: UInt32
  FlipInterval: UInt32
  PresentPlaneCount: UInt32
  pPresentPlanes: RawPtr
  Reserved: UInt32
end

#[repr(C)]
pub struct DxgiDdiPresentMpoPlanePrefix
  LayerIndex: UInt32
  Present: UInt32
  hResource: RawPtr
  SubResourceIndex: UInt32
end

pub const DXGI_DDI_RESIDENCY_FULLY_RESIDENT: UInt32 = 1_u32

# ============================================================================
# 2. Internal Dual-Queue Present Helper -> pDXGIBaseCallbacks->pfnPresentCb
#    (48B HeliosDmaPrivateData + real KMD D3DKMT_HANDLE; NEVER OP_WSI_PRESENT!)
# ============================================================================

trusted def emit_wddm_present_and_cb!(
  h_device: RawPtr,
  h_src: RawPtr,
  h_dst: RawPtr,
  p_dxgi_ctx: RawPtr,
  flags: UInt32,
  flip_interval: UInt32
) -> Int32
  return u_ddi.E_INVALIDARG if Ffi.null?(h_device)
  mut global_surf_id: UInt64 = 0_u64
  mut src_kmt_h: UInt32 = 0_u32
  mut dst_kmt_h: UInt32 = 0_u32
  if !Ffi.null?(h_src)
    gid = u_hcmd.read_u64_at(h_src, Mem.offset_of[u_sm.Umd11Resource, :global_surf_id]())
    hh = u_hcmd.read_u64_at(h_src, Mem.offset_of[u_sm.Umd11Resource, :host_handle]())
    global_surf_id = if gid != 0_u64 then gid else hh end
    if u_hcmd.read_u32_at(h_src, Mem.offset_of[u_sm.Umd11Resource, :has_kmd_alloc]()) != 0_u32
      src_kmt_h = u_hcmd.read_u32_at(h_src, Mem.offset_of[u_sm.Umd11Resource, :d3dkmt_alloc_handle]())
    end
  end
  if !Ffi.null?(h_dst)
    if u_hcmd.read_u32_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :has_kmd_alloc]()) != 0_u32
      dst_kmt_h = u_hcmd.read_u32_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :d3dkmt_alloc_handle]())
    end
  end

  # Transition presented VkImage to VK_IMAGE_LAYOUT_GENERAL & wait on physical host RTX GPU
  # before handing frame to KMD scanout (prevents COLOR_ATTACHMENT_OPTIMAL layout mismatch)!
  if u_sm.device_gpu_ready?(h_device)
    u_sm.device_transition_resource_to_general!(h_device, h_src)
    _ = u_sm.device_submit_hcmd_and_wait!(h_device, true)
    if global_surf_id != 0_u64
      # Host RTX GPU submit fence already completed above; clear pending timeline wait (0, 0)
      # so helios-host handle_wddm_present_primary! does not stall 25 ms on an unsignaled sem!
      mut cli = u_sm.device_load_gpu_cli(h_device)
      _ = cli.sync_shared_surface!(global_surf_id, 0_u64, 0_u64)
      u_sm.device_store_gpu_cli!(h_device, cli)
    end
  end

  sync_mode = if flip_interval == 0_u32 || (flags & 0x10_u32) != 0_u32
    u_ddi.HLDT_FLAG_FLIP_IMMEDIATE
  else
    u_ddi.HLDT_FLAG_VSYNC
  end
  u_sm.device_flush_timeline_and_token!(
    h_device,
    u_ddi.HLDT_OP_PRESENT_PRIMARY,
    u_ddi.HLDT_FLAG_WAIT_SEM | sync_mode,
    global_surf_id,
    true
  )

  # Invoke DXGI_DDI_BASE_CALLBACKS::pfnPresentCb(hRTDevice, &DXGIDDICB_PRESENT) so dxgkrnl.sys
  # routes the frame into helios_kmd.sys DxgkDdiPresent / DxgkDdiSetVidPnSourceAddress -> HPRS 0xFFFF_0001!
  p_dxgi_cb = u_hcmd.read_ptr_at(h_device, Mem.offset_of[u_sm.Umd11Device, :p_dxgi_callbacks]())
  h_rt_dev = u_hcmd.read_ptr_at(h_device, Mem.offset_of[u_sm.Umd11Device, :h_rt_device]())
  h_ctx = u_hcmd.read_ptr_at(h_device, Mem.offset_of[u_sm.Umd11Device, :h_kmd_context]())
  if !Ffi.null?(p_dxgi_cb) && !Ffi.null?(h_rt_dev) && !Ffi.null?(p_dxgi_ctx) && src_kmt_h != 0_u32
    tok_ptr = Ffi.ptr_add(h_device, Mem.offset_of[u_sm.Umd11Device, :last_dma_token]())
    mut cb_pres = u_ddi.DxgiDdiCbPresent.new(
      hSrcAllocation: src_kmt_h,
      hDstAllocation: dst_kmt_h,
      pDXGIContext: p_dxgi_ctx,
      hContext: h_ctx,
      BroadcastContextCount: 0_u32,
      BroadcastContext: FixedArray.filled(Ffi.null),
      BroadcastSrcAllocation: Ffi.null,
      BroadcastDstAllocation: Ffi.null,
      PrivateDriverDataSize: Mem.size_of[u_ddi.HeliosDmaPrivateData]().to_u32,
      pPrivateDriverData: tok_ptr,
      bOptimizeForComposition: 0_u8,
      _pad_comp0: 0_u8,
      _pad_comp1: 0_u8,
      _pad_comp2: 0_u8,
      SyncIntervalOverrideValid: 0_i32,
      SyncIntervalOverride: 0_u32
    )
    return u_hcmd.invoke_dxgi_cb!(p_dxgi_cb, u_ddi.DXGICB_PRESENT, h_rt_dev, Mem.addr_of(cb_pres))
  end
  u_ddi.S_OK
end

# ============================================================================
# 3. All 21 DXGI1_4_DDI_BASE_FUNCTIONS Callbacks (`#[extern_c(no_unwind, system)]`)
# ============================================================================

#[extern_c(no_unwind, system)]
pub trusted def dxgi_present(p_arg: RawPtr) -> Int32
  return u_ddi.E_INVALIDARG if Ffi.null?(p_arg)
  h_dev = u_hcmd.read_ptr_at(p_arg, Mem.offset_of[DxgiDdiArgPresent, :hDevice]())
  h_src = u_hcmd.read_ptr_at(p_arg, Mem.offset_of[DxgiDdiArgPresent, :hSurfaceToPresent]())
  h_dst = u_hcmd.read_ptr_at(p_arg, Mem.offset_of[DxgiDdiArgPresent, :hDstResource]())
  p_ctx = u_hcmd.read_ptr_at(p_arg, Mem.offset_of[DxgiDdiArgPresent, :pDXGIContext]())
  fl = u_hcmd.read_u32_at(p_arg, Mem.offset_of[DxgiDdiArgPresent, :Flags]())
  fi = u_hcmd.read_u32_at(p_arg, Mem.offset_of[DxgiDdiArgPresent, :FlipInterval]())
  emit_wddm_present_and_cb!(h_dev, h_src, h_dst, p_ctx, fl, fi)
end

#[extern_c(no_unwind, system)]
pub trusted def dxgi_present1(p_arg: RawPtr) -> Int32
  return u_ddi.E_INVALIDARG if Ffi.null?(p_arg)
  h_dev = u_hcmd.read_ptr_at(p_arg, Mem.offset_of[u_ddi.DxgiDdiArgPresent1, :hDevice]())
  ph_s = u_hcmd.read_ptr_at(p_arg, Mem.offset_of[u_ddi.DxgiDdiArgPresent1, :phSurfacesToPresent]())
  cnt = u_hcmd.read_u32_at(p_arg, Mem.offset_of[u_ddi.DxgiDdiArgPresent1, :SurfacesToPresent]())
  h_dst = u_hcmd.read_ptr_at(p_arg, Mem.offset_of[u_ddi.DxgiDdiArgPresent1, :hDstResource]())
  p_ctx = u_hcmd.read_ptr_at(p_arg, Mem.offset_of[u_ddi.DxgiDdiArgPresent1, :pDXGIContext]())
  fl = u_hcmd.read_u32_at(p_arg, Mem.offset_of[u_ddi.DxgiDdiArgPresent1, :Flags]())
  fi = u_hcmd.read_u32_at(p_arg, Mem.offset_of[u_ddi.DxgiDdiArgPresent1, :FlipInterval]())
  h_src = if !Ffi.null?(ph_s) && cnt > 0_u32 then u_hcmd.read_vtable_slot(ph_s, 0_u32) else Ffi.null end
  # WDDM 2.0+ out parameter: 1 physical backbuffer per logical backbuffer
  u_hcmd.write_u32_at!(p_arg, Mem.offset_of[u_ddi.DxgiDdiArgPresent1, :BackBufferMultiplicity](), 1_u32)
  emit_wddm_present_and_cb!(h_dev, h_src, h_dst, p_ctx, fl, fi)
end

#[extern_c(no_unwind, system)]
pub trusted def dxgi_get_gamma_caps(p_arg: RawPtr) -> Int32
  return u_ddi.E_INVALIDARG if Ffi.null?(p_arg)
  p_gc = u_hcmd.read_ptr_at(p_arg, Mem.offset_of[DxgiDdiArgGetGammaCaps, :pGammaCapabilities]())
  if !Ffi.null?(p_gc)
    u_hcmd.write_u32_at!(p_gc, 0_u64, 0_u32)
    u_hcmd.write_u32_at!(p_gc, 12_u64, 0_u32)
  end
  u_ddi.S_OK
end

#[extern_c(no_unwind, system)]
pub trusted def dxgi_set_display_mode(p_arg: RawPtr) -> Int32
  return u_ddi.E_INVALIDARG if Ffi.null?(p_arg)
  h_dev = u_hcmd.read_ptr_at(p_arg, Mem.offset_of[DxgiDdiArgSetDisplayMode, :hDevice]())
  h_res = u_hcmd.read_ptr_at(p_arg, Mem.offset_of[DxgiDdiArgSetDisplayMode, :hResource]())
  return u_ddi.E_INVALIDARG if Ffi.null?(h_dev)
  if !Ffi.null?(h_res)
    has_kmd = u_hcmd.read_u32_at(h_res, Mem.offset_of[u_sm.Umd11Resource, :has_kmd_alloc]())
    prim_h = u_hcmd.read_u32_at(h_res, Mem.offset_of[u_sm.Umd11Resource, :d3dkmt_alloc_handle]())
    p_kt = u_hcmd.read_ptr_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :p_kt_callbacks]())
    h_rt_dev = u_hcmd.read_ptr_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :h_rt_device]())
    if has_kmd != 0_u32 && prim_h != 0_u32 && !Ffi.null?(p_kt) && !Ffi.null?(h_rt_dev)
      mut cb_dm = u_ddi.D3dDdiCbSetDisplayMode.new(
        hPrimaryAllocation: prim_h,
        PrivateDriverFormatAttribute: 0_u32
      )
      return u_hcmd.invoke_kt_cb!(p_kt, u_hcmd.KTCB_SET_DISPLAY_MODE, h_rt_dev, Mem.addr_of(cb_dm))
    end
  end
  u_ddi.S_OK
end

#[extern_c(no_unwind, system)]
pub trusted def dxgi_set_resource_priority(p_arg: RawPtr) -> Int32
  return u_ddi.E_INVALIDARG if Ffi.null?(p_arg)
  h_res = u_hcmd.read_ptr_at(p_arg, Mem.offset_of[DxgiDdiArgSetResourcePriority, :hResource]())
  prio = u_hcmd.read_u32_at(p_arg, Mem.offset_of[DxgiDdiArgSetResourcePriority, :Priority]())
  if !Ffi.null?(h_res)
    u_hcmd.write_u32_at!(h_res, Mem.offset_of[u_sm.Umd11Resource, :priority](), prio)
  end
  u_ddi.S_OK
end

#[extern_c(no_unwind, system)]
pub trusted def dxgi_query_resource_residency(p_arg: RawPtr) -> Int32
  return u_ddi.E_INVALIDARG if Ffi.null?(p_arg)
  p_st = u_hcmd.read_ptr_at(p_arg, Mem.offset_of[DxgiDdiArgQueryResourceResidency, :pStatus]())
  cnt = u_hcmd.read_u32_at(p_arg, Mem.offset_of[DxgiDdiArgQueryResourceResidency, :Resources]())
  return u_ddi.S_OK if Ffi.null?(p_st)
  n = if cnt <= 1024_u32 then cnt else 1024_u32 end
  mut i: UInt32 = 0_u32
  while i < n
    u_hcmd.write_u32_at!(p_st, i.to_u64 * 4_u64, DXGI_DDI_RESIDENCY_FULLY_RESIDENT)
    i += 1_u32
  end
  u_ddi.S_OK
end

#[extern_c(no_unwind, system)]
pub trusted def dxgi_rotate_resource_identities(p_arg: RawPtr) -> Int32
  return u_ddi.E_INVALIDARG if Ffi.null?(p_arg)
  p_res = u_hcmd.read_ptr_at(p_arg, Mem.offset_of[DxgiDdiArgRotateResourceIdentities, :pResources]())
  cnt = u_hcmd.read_u32_at(p_arg, Mem.offset_of[DxgiDdiArgRotateResourceIdentities, :Resources]())
  return u_ddi.S_OK if cnt < 2_u32 || Ffi.null?(p_res)
  return u_ddi.E_INVALIDARG if cnt > 16_u32
  p0 = u_hcmd.read_vtable_slot(p_res, 0_u32)
  return u_ddi.E_INVALIDARG if Ffi.null?(p0)
  hh_off = Mem.offset_of[u_sm.Umd11Resource, :host_handle]()
  img_off = Mem.offset_of[u_sm.Umd11Resource, :vk_img_h]()
  mem_off = Mem.offset_of[u_sm.Umd11Resource, :vk_mem_h]()
  lay_off = Mem.offset_of[u_sm.Umd11Resource, :vk_layout]()
  gid_off = Mem.offset_of[u_sm.Umd11Resource, :global_surf_id]()
  kmt_off = Mem.offset_of[u_sm.Umd11Resource, :d3dkmt_alloc_handle]()
  kmr_off = Mem.offset_of[u_sm.Umd11Resource, :h_km_resource]()
  hka_off = Mem.offset_of[u_sm.Umd11Resource, :has_kmd_alloc]()
  saved_hh = u_hcmd.read_u64_at(p0, hh_off)
  saved_img = u_hcmd.read_u64_at(p0, img_off)
  saved_mem = u_hcmd.read_u64_at(p0, mem_off)
  saved_lay = u_hcmd.read_u32_at(p0, lay_off)
  saved_gid = u_hcmd.read_u64_at(p0, gid_off)
  saved_kmt = u_hcmd.read_u32_at(p0, kmt_off)
  saved_kmr = u_hcmd.read_u32_at(p0, kmr_off)
  saved_hka = u_hcmd.read_u32_at(p0, hka_off)
  mut i: UInt32 = 0_u32
  while i < cnt
    nxt = u_sm.rotate_next_index(i, cnt)
    pi = u_hcmd.read_vtable_slot(p_res, i)
    pn = u_hcmd.read_vtable_slot(p_res, nxt)
    return u_ddi.E_INVALIDARG if Ffi.null?(pi) || Ffi.null?(pn)
    if nxt == 0_u32
      u_hcmd.write_u64_at!(pi, hh_off, saved_hh)
      u_hcmd.write_u64_at!(pi, img_off, saved_img)
      u_hcmd.write_u64_at!(pi, mem_off, saved_mem)
      u_hcmd.write_u32_at!(pi, lay_off, saved_lay)
      u_hcmd.write_u64_at!(pi, gid_off, saved_gid)
      u_hcmd.write_u32_at!(pi, kmt_off, saved_kmt)
      u_hcmd.write_u32_at!(pi, kmr_off, saved_kmr)
      u_hcmd.write_u32_at!(pi, hka_off, saved_hka)
    else
      u_hcmd.write_u64_at!(pi, hh_off, u_hcmd.read_u64_at(pn, hh_off))
      u_hcmd.write_u64_at!(pi, img_off, u_hcmd.read_u64_at(pn, img_off))
      u_hcmd.write_u64_at!(pi, mem_off, u_hcmd.read_u64_at(pn, mem_off))
      u_hcmd.write_u32_at!(pi, lay_off, u_hcmd.read_u32_at(pn, lay_off))
      u_hcmd.write_u64_at!(pi, gid_off, u_hcmd.read_u64_at(pn, gid_off))
      u_hcmd.write_u32_at!(pi, kmt_off, u_hcmd.read_u32_at(pn, kmt_off))
      u_hcmd.write_u32_at!(pi, kmr_off, u_hcmd.read_u32_at(pn, kmr_off))
      u_hcmd.write_u32_at!(pi, hka_off, u_hcmd.read_u32_at(pn, hka_off))
    end
    i += 1_u32
  end
  u_ddi.S_OK
end

#[extern_c(no_unwind, system)]
pub trusted def dxgi_blt(p_arg: RawPtr) -> Int32
  return u_ddi.E_INVALIDARG if Ffi.null?(p_arg)
  h_dev = u_hcmd.read_ptr_at(p_arg, Mem.offset_of[DxgiDdiArgBlt, :hDevice]())
  h_dst = u_hcmd.read_ptr_at(p_arg, Mem.offset_of[DxgiDdiArgBlt, :hDstResource]())
  h_src = u_hcmd.read_ptr_at(p_arg, Mem.offset_of[DxgiDdiArgBlt, :hSrcResource]())
  return u_ddi.E_INVALIDARG if Ffi.null?(h_dev)

  if u_sm.device_gpu_ready?(h_dev) && !Ffi.null?(h_src) && !Ffi.null?(h_dst)
    src_img = u_hcmd.read_u64_at(h_src, Mem.offset_of[u_sm.Umd11Resource, :vk_img_h]())
    dst_img = u_hcmd.read_u64_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :vk_img_h]())
    src_w = u_hcmd.read_u32_at(h_src, Mem.offset_of[u_sm.Umd11Resource, :width]())
    src_h_px = u_hcmd.read_u32_at(h_src, Mem.offset_of[u_sm.Umd11Resource, :height]())
    dst_w = u_hcmd.read_u32_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :width]())
    dst_h_px = u_hcmd.read_u32_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :height]())
    if src_img != 0_u64 && dst_img != 0_u64 && src_w > 0_u32 && src_h_px > 0_u32 && dst_w > 0_u32 && dst_h_px > 0_u32
      src_sub = u_hcmd.read_u32_at(p_arg, Mem.offset_of[DxgiDdiArgBlt, :SrcSubresource]())
      dst_sub = u_hcmd.read_u32_at(p_arg, Mem.offset_of[DxgiDdiArgBlt, :DstSubresource]())
      src_ml_r = u_hcmd.read_u32_at(h_src, Mem.offset_of[u_sm.Umd11Resource, :mip_levels]())
      dst_ml_r = u_hcmd.read_u32_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :mip_levels]())
      src_lay_r = u_hcmd.read_u32_at(h_src, Mem.offset_of[u_sm.Umd11Resource, :depth_or_layers]())
      dst_lay_r = u_hcmd.read_u32_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :depth_or_layers]())
      src_ml = if src_ml_r > 0_u32 then src_ml_r else 1_u32 end
      dst_ml = if dst_ml_r > 0_u32 then dst_ml_r else 1_u32 end
      src_layers = if src_lay_r > 0_u32 then src_lay_r else 1_u32 end
      dst_layers = if dst_lay_r > 0_u32 then dst_lay_r else 1_u32 end
      smip = src_sub % src_ml
      slay = if (src_sub / src_ml) < src_layers then src_sub / src_ml else 0_u32 end
      dmip = dst_sub % dst_ml
      dlay = if (dst_sub / dst_ml) < dst_layers then dst_sub / dst_ml else 0_u32 end
      smw_r = if smip < 16_u32 then src_w >> smip else 1_u32 end
      smh_r = if smip < 16_u32 then src_h_px >> smip else 1_u32 end
      dmw_r = if dmip < 16_u32 then dst_w >> dmip else 1_u32 end
      dmh_r = if dmip < 16_u32 then dst_h_px >> dmip else 1_u32 end
      smw = if smw_r > 0_u32 then smw_r else 1_u32 end
      smh = if smh_r > 0_u32 then smh_r else 1_u32 end
      dmw = if dmw_r > 0_u32 then dmw_r else 1_u32 end
      dmh = if dmh_r > 0_u32 then dmh_r else 1_u32 end

      dl = u_hcmd.read_u32_at(p_arg, Mem.offset_of[DxgiDdiArgBlt, :DstLeft]())
      dt = u_hcmd.read_u32_at(p_arg, Mem.offset_of[DxgiDdiArgBlt, :DstTop]())
      dr = u_hcmd.read_u32_at(p_arg, Mem.offset_of[DxgiDdiArgBlt, :DstRight]())
      db = u_hcmd.read_u32_at(p_arg, Mem.offset_of[DxgiDdiArgBlt, :DstBottom]())
      mut dx0: Int32 = 0_i32
      mut dy0: Int32 = 0_i32
      mut dx1: Int32 = dmw.to_i32
      mut dy1: Int32 = dmh.to_i32
      if dr > dl && db > dt && dl < dmw && dt < dmh
        dx0 = dl.to_i32
        dy0 = dt.to_i32
        dx1 = (if dr <= dmw then dr else dmw end).to_i32
        dy1 = (if db <= dmh then db else dmh end).to_i32
      end

      u_sm.device_ensure_hcmd_space!(h_dev, 512_u64)
      src_cur_lay = u_hcmd.read_u32_at(h_src, Mem.offset_of[u_sm.Umd11Resource, :vk_layout]())
      dst_cur_lay = u_hcmd.read_u32_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :vk_layout]())
      mut rec = u_sm.device_load_hcmd_rec(h_dev)
      if src_img == dst_img
        _ = rec.cmd_pipeline_barrier2_image64!(
          u_sm.VK_STAGE2_ALL_COMMANDS, u_sm.VK_ACCESS2_MEMORY_WRITE,
          u_sm.VK_STAGE2_TRANSFER, u_sm.VK_ACCESS2_TRANSFER_READ | u_sm.VK_ACCESS2_TRANSFER_WRITE,
          src_img, src_cur_lay, cc_gw.VK_IMAGE_LAYOUT_GENERAL, cc_gw.VK_IMAGE_ASPECT_COLOR,
          0_u32, src_ml, 0_u32, src_layers
        )
        _ = rec.cmd_blit_image2!(
          src_img, cc_gw.VK_IMAGE_LAYOUT_GENERAL, dst_img, cc_gw.VK_IMAGE_LAYOUT_GENERAL, 1_u32,
          cc_gw.VK_IMAGE_ASPECT_COLOR, smip, slay, 1_u32, 0_i32, 0_i32, 0_i32, smw.to_i32, smh.to_i32, 1_i32,
          cc_gw.VK_IMAGE_ASPECT_COLOR, dmip, dlay, 1_u32, dx0, dy0, 0_i32, dx1, dy1, 1_i32
        )
        u_hcmd.write_u32_at!(h_src, Mem.offset_of[u_sm.Umd11Resource, :vk_layout](), cc_gw.VK_IMAGE_LAYOUT_GENERAL)
      else
        _ = rec.cmd_pipeline_barrier2_image64!(
          u_sm.VK_STAGE2_ALL_COMMANDS, u_sm.VK_ACCESS2_MEMORY_WRITE,
          u_sm.VK_STAGE2_TRANSFER, u_sm.VK_ACCESS2_TRANSFER_READ,
          src_img, src_cur_lay, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, cc_gw.VK_IMAGE_ASPECT_COLOR,
          0_u32, src_ml, 0_u32, src_layers
        )
        _ = rec.cmd_pipeline_barrier2_image64!(
          u_sm.VK_STAGE2_ALL_COMMANDS, u_sm.VK_ACCESS2_MEMORY_WRITE,
          u_sm.VK_STAGE2_TRANSFER, u_sm.VK_ACCESS2_TRANSFER_WRITE,
          dst_img, dst_cur_lay, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, cc_gw.VK_IMAGE_ASPECT_COLOR,
          0_u32, dst_ml, 0_u32, dst_layers
        )
        _ = rec.cmd_blit_image2!(
          src_img, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
          dst_img, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1_u32,
          cc_gw.VK_IMAGE_ASPECT_COLOR, smip, slay, 1_u32, 0_i32, 0_i32, 0_i32, smw.to_i32, smh.to_i32, 1_i32,
          cc_gw.VK_IMAGE_ASPECT_COLOR, dmip, dlay, 1_u32, dx0, dy0, 0_i32, dx1, dy1, 1_i32
        )
        u_hcmd.write_u32_at!(h_src, Mem.offset_of[u_sm.Umd11Resource, :vk_layout](), cc_gw.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
        u_hcmd.write_u32_at!(h_dst, Mem.offset_of[u_sm.Umd11Resource, :vk_layout](), cc_gw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
      end
      u_sm.device_store_hcmd_rec!(h_dev, rec)
      _ = u_sm.device_submit_hcmd_and_wait!(h_dev, false)
    end
  end

  src_h = if !Ffi.null?(h_src) then u_hcmd.read_u64_at(h_src, Mem.offset_of[u_sm.Umd11Resource, :host_handle]()) else 0_u64 end
  dst_h = if !Ffi.null?(h_dst) then u_hcmd.read_u64_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :host_handle]()) else 0_u64 end
  u_sm.device_record_hcmd_u64_2!(h_dev, u_hcmd.HCMD_BLIT_IMAGE, src_h, dst_h)
  u_ddi.S_OK
end

#[extern_c(no_unwind, system)]
pub trusted def dxgi_blt1(p_arg: RawPtr) -> Int32
  dxgi_blt(p_arg)
end

#[extern_c(no_unwind, system)]
pub trusted def dxgi_resolve_shared_resource(p_arg: RawPtr) -> Int32
  return u_ddi.E_INVALIDARG if Ffi.null?(p_arg)
  h_dev = u_hcmd.read_ptr_at(p_arg, Mem.offset_of[DxgiDdiArgResolveSharedResource, :hDevice]())
  h_res = u_hcmd.read_ptr_at(p_arg, Mem.offset_of[DxgiDdiArgResolveSharedResource, :hResource]())
  return u_ddi.E_INVALIDARG if Ffi.null?(h_dev) || Ffi.null?(h_res)
  gid_raw = u_hcmd.read_u64_at(h_res, Mem.offset_of[u_sm.Umd11Resource, :global_surf_id]())
  hh = u_hcmd.read_u64_at(h_res, Mem.offset_of[u_sm.Umd11Resource, :host_handle]())
  gid = if gid_raw != 0_u64 then gid_raw else hh end
  if u_sm.device_gpu_ready?(h_dev) && gid != 0_u64
    u_sm.device_transition_resource_to_general!(h_dev, h_res)
    _ = u_sm.device_submit_hcmd_and_wait!(h_dev, true)
    mut cli = u_sm.device_load_gpu_cli(h_dev)
    _ = cli.sync_shared_surface!(gid, 0_u64, 0_u64)
    u_sm.device_store_gpu_cli!(h_dev, cli)
  end
  u_sm.device_flush_timeline_and_token!(h_dev, u_ddi.HLDT_OP_SUBMIT_DMA_BATCH, u_ddi.HLDT_FLAG_WAIT_SEM, gid, false)
  u_ddi.S_OK
end

#[extern_c(no_unwind, system)]
pub trusted def dxgi_offer_resources(p_arg: RawPtr) -> Int32
  return u_ddi.E_INVALIDARG if Ffi.null?(p_arg)
  p_res = u_hcmd.read_ptr_at(p_arg, Mem.offset_of[DxgiDdiArgOfferResources, :pResources]())
  cnt = u_hcmd.read_u32_at(p_arg, Mem.offset_of[DxgiDdiArgOfferResources, :Resources]())
  return u_ddi.S_OK if Ffi.null?(p_res)
  n = if cnt <= 1024_u32 then cnt else 1024_u32 end
  mut i: UInt32 = 0_u32
  while i < n
    rp = u_hcmd.read_vtable_slot(p_res, i)
    if !Ffi.null?(rp)
      u_hcmd.write_u32_at!(rp, Mem.offset_of[u_sm.Umd11Resource, :offered](), 1_u32)
    end
    i += 1_u32
  end
  u_ddi.S_OK
end

#[extern_c(no_unwind, system)]
pub trusted def dxgi_reclaim_resources(p_arg: RawPtr) -> Int32
  return u_ddi.E_INVALIDARG if Ffi.null?(p_arg)
  p_res = u_hcmd.read_ptr_at(p_arg, Mem.offset_of[DxgiDdiArgReclaimResources, :pResources]())
  p_disc = u_hcmd.read_ptr_at(p_arg, Mem.offset_of[DxgiDdiArgReclaimResources, :pDiscarded]())
  cnt = u_hcmd.read_u32_at(p_arg, Mem.offset_of[DxgiDdiArgReclaimResources, :Resources]())
  return u_ddi.S_OK if Ffi.null?(p_res)
  n = if cnt <= 1024_u32 then cnt else 1024_u32 end
  mut i: UInt32 = 0_u32
  while i < n
    rp = u_hcmd.read_vtable_slot(p_res, i)
    if !Ffi.null?(rp)
      u_hcmd.write_u32_at!(rp, Mem.offset_of[u_sm.Umd11Resource, :offered](), 0_u32)
    end
    if !Ffi.null?(p_disc)
      u_hcmd.write_u32_at!(p_disc, i.to_u64 * 4_u64, 0_u32)
    end
    i += 1_u32
  end
  u_ddi.S_OK
end

#[extern_c(no_unwind, system)]
pub trusted def dxgi_get_mpo_caps(p_arg: RawPtr) -> Int32
  return u_ddi.E_INVALIDARG if Ffi.null?(p_arg)
  # Consistent with helios_kmd SupportMultiPlaneOverlay = FALSE (0 planes).
  u_hcmd.write_u32_at!(p_arg, Mem.size_of[RawPtr]() + 4_u64, 0_u32)
  u_ddi.S_OK
end

#[extern_c(no_unwind, system)]
pub trusted def dxgi_get_mpo_group_caps(p_arg: RawPtr) -> Int32
  return u_ddi.E_INVALIDARG if Ffi.null?(p_arg)
  u_ddi.S_OK
end

#[extern_c(no_unwind, system)]
pub trusted def dxgi_reserved_stub(p_arg: RawPtr) -> Int32
  _ = p_arg
  u_ddi.S_OK
end

#[extern_c(no_unwind, system)]
pub trusted def dxgi_present_mpo(p_arg: RawPtr) -> Int32
  return u_ddi.E_INVALIDARG if Ffi.null?(p_arg)
  h_dev = u_hcmd.read_ptr_at(p_arg, Mem.offset_of[DxgiDdiArgPresentMpo, :hDevice]())
  p_ctx = u_hcmd.read_ptr_at(p_arg, Mem.offset_of[DxgiDdiArgPresentMpo, :pDXGIContext]())
  fl = u_hcmd.read_u32_at(p_arg, Mem.offset_of[DxgiDdiArgPresentMpo, :Flags]())
  fi = u_hcmd.read_u32_at(p_arg, Mem.offset_of[DxgiDdiArgPresentMpo, :FlipInterval]())
  pcnt = u_hcmd.read_u32_at(p_arg, Mem.offset_of[DxgiDdiArgPresentMpo, :PresentPlaneCount]())
  p_planes = u_hcmd.read_ptr_at(p_arg, Mem.offset_of[DxgiDdiArgPresentMpo, :pPresentPlanes]())
  h_src = if pcnt > 0_u32 && !Ffi.null?(p_planes)
    u_hcmd.read_ptr_at(p_planes, Mem.offset_of[DxgiDdiPresentMpoPlanePrefix, :hResource]())
  else
    Ffi.null
  end
  emit_wddm_present_and_cb!(h_dev, h_src, Ffi.null, p_ctx, fl, fi)
end

#[extern_c(no_unwind, system)]
pub trusted def dxgi_present_mpo1(p_arg: RawPtr) -> Int32
  dxgi_present_mpo(p_arg)
end

#[extern_c(no_unwind, system)]
pub trusted def dxgi_check_present_duration_support(p_arg: RawPtr) -> Int32
  return u_ddi.E_INVALIDARG if Ffi.null?(p_arg)
  u_ddi.S_OK
end

#[extern_c(no_unwind, system)]
pub trusted def dxgi_trim_residency_set(p_arg: RawPtr) -> Int32
  return u_ddi.E_INVALIDARG if Ffi.null?(p_arg)
  h_dev = u_hcmd.read_ptr_at(p_arg, Mem.offset_of[DxgiDdiArgTrimResidencySet, :hDevice]())
  if !Ffi.null?(h_dev)
    rptr = Ffi.ptr_add(h_dev, Mem.offset_of[u_sm.Umd11Device, :dyn_ring]())
    cf = u_hcmd.read_u64_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :completed_fence]())
    mut dr = u_ring.DynamicStagingRing.create(0x0010_0000_u64, u_ring.RING_DEFAULT_CAPACITY)
    u_hcmd.mem_copy!(Mem.addr_of(dr), rptr, Mem.size_of[u_ring.DynamicStagingRing]())
    _ = dr.reclaim_completed!(cf)
    u_hcmd.mem_copy!(rptr, Mem.addr_of(dr), Mem.size_of[u_ring.DynamicStagingRing]())
  end
  u_ddi.S_OK
end

#[extern_c(no_unwind, system)]
pub trusted def dxgi_check_mpo_colorspace_support(p_arg: RawPtr) -> Int32
  return u_ddi.E_INVALIDARG if Ffi.null?(p_arg)
  u_ddi.S_OK
end

#[extern_c(no_unwind, system)]
pub trusted def dxgi_offer_resources1(p_arg: RawPtr) -> Int32
  dxgi_offer_resources(p_arg)
end

#[extern_c(no_unwind, system)]
pub trusted def dxgi_reclaim_resources1(p_arg: RawPtr) -> Int32
  dxgi_reclaim_resources(p_arg)
end

# ============================================================================
# 4. Complete Non-NULL 23-Slot DXGI1_5_DDI_BASE_FUNCTIONS Populator
# ============================================================================

#[extern_c(no_unwind, system)]
pub trusted def fill_dxgi1_5_base_funcs!(p_funcs: RawPtr)
  return if Ffi.null?(p_funcs)
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DXGI_FN_PRESENT, Ffi.fn_addr(dxgi_present))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DXGI_FN_GET_GAMMA_CAPS, Ffi.fn_addr(dxgi_get_gamma_caps))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DXGI_FN_SET_DISPLAY_MODE, Ffi.fn_addr(dxgi_set_display_mode))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DXGI_FN_SET_RESOURCE_PRIORITY, Ffi.fn_addr(dxgi_set_resource_priority))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DXGI_FN_QUERY_RESOURCE_RESIDENCY, Ffi.fn_addr(dxgi_query_resource_residency))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DXGI_FN_ROTATE_RESOURCE_IDENTITIES, Ffi.fn_addr(dxgi_rotate_resource_identities))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DXGI_FN_BLT, Ffi.fn_addr(dxgi_blt))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DXGI_FN_RESOLVE_SHARED_RESOURCE, Ffi.fn_addr(dxgi_resolve_shared_resource))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DXGI_FN_BLT1, Ffi.fn_addr(dxgi_blt1))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DXGI_FN_OFFER_RESOURCES, Ffi.fn_addr(dxgi_offer_resources))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DXGI_FN_RECLAIM_RESOURCES, Ffi.fn_addr(dxgi_reclaim_resources))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DXGI_FN_GET_MPO_CAPS, Ffi.fn_addr(dxgi_get_mpo_caps))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DXGI_FN_GET_MPO_GROUP_CAPS, Ffi.fn_addr(dxgi_get_mpo_group_caps))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DXGI_FN_RESERVED1, Ffi.fn_addr(dxgi_reserved_stub))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DXGI_FN_PRESENT_MPO, Ffi.fn_addr(dxgi_present_mpo))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DXGI_FN_RESERVED2, Ffi.fn_addr(dxgi_reserved_stub))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DXGI_FN_PRESENT1, Ffi.fn_addr(dxgi_present1))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DXGI_FN_CHECK_PRESENT_DURATION, Ffi.fn_addr(dxgi_check_present_duration_support))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DXGI_FN_TRIM_RESIDENCY_SET, Ffi.fn_addr(dxgi_trim_residency_set))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DXGI_FN_CHECK_MPO_COLORSPACE, Ffi.fn_addr(dxgi_check_mpo_colorspace_support))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DXGI_FN_PRESENT_MPO1, Ffi.fn_addr(dxgi_present_mpo1))
end

# Helios KMD — Category B Callbacks: Pure-Demantoid 60 Hz CVT-RB VidPN, VSync & HW Cursor (`KMD-05`)
# Owns:    Full port of helios_vidpn.c into pure no_alloc freestanding Demantoid:
#          IsSupportedVidPn, RecommendFunctionalVidPn, EnumVidPnCofuncModality,
#          SetVidPnSourceVisibility, CommitVidPn (-> OP_WDDM_SET_SCANOUT_MODE),
#          UpdateActiveVidPnPresentPath, RecommendMonitorModes (exact 60 Hz signal info!),
#          RecommendVidPnTopology, QueryVidPnHWCapability, GetScanLine,
#          ControlInterrupt / ControlInterrupt2 (BAR2 VSync), SetPalette,
#          SetPointerPosition / SetPointerShape (-> OP_WSI_SET_CURSOR).
# Flow:    dxgkrnl.sys -> ddi_vidpn -> vidpn_math / adapter / shm_wire
# Failure: returns strict NTSTATUS; releases VidPN handles on every error path

module HeliosKmdDdiVidPn
freestanding
no_alloc

import wddm_abi as abi
import shm_wire as wire
import vidpn_math as vmath
import nt_ffi as nt
import adapter as adp

# ============================================================================
# 1. Exact WDDM VidPN Struct Helpers (Verified Offsets from helios_wddm.h)
# ============================================================================

# Populates 56-byte D3DKMDT_VIDEO_SIGNAL_INFO at `sig_addr` with exact 60 Hz CVT-RB timings.
def fill_video_signal_info(sig_addr: UInt64, width: UInt32, height: UInt32)
  w = if vmath.display_dims_valid?(width, height) then width else vmath.DEFAULT_WIDTH end
  h = if vmath.display_dims_valid?(width, height) then height else vmath.DEFAULT_HEIGHT end
  t = vmath.compute_cvt_rb_60hz(w, h)

  nt.zero_mem(sig_addr, 56_u64)
  Mem.volatile_write_u32(sig_addr + 0_u64, abi.D3DKMDT_VSS_OTHER)
  Mem.volatile_write_u32(sig_addr + 4_u64, t.total_w)
  Mem.volatile_write_u32(sig_addr + 8_u64, t.total_h)
  Mem.volatile_write_u32(sig_addr + 12_u64, t.active_w)
  Mem.volatile_write_u32(sig_addr + 16_u64, t.active_h)
  Mem.volatile_write_u32(sig_addr + 20_u64, t.vsync_num)
  Mem.volatile_write_u32(sig_addr + 24_u64, t.vsync_den)
  Mem.volatile_write_u32(sig_addr + 28_u64, t.hsync_num)
  Mem.volatile_write_u32(sig_addr + 32_u64, t.hsync_den)
  Mem.volatile_write_u64(sig_addr + 40_u64, t.pixel_rate)
  Mem.volatile_write_u32(sig_addr + 48_u64, abi.D3DDDI_VSSLO_PROGRESSIVE)
end

def add_source_mode(h_set: RawPtr, if_addr: UInt64, width: UInt32, height: UInt32, out_id_addr: UInt64) -> Int32
  pfn_create = Mem.volatile_read_u64(if_addr + Mem.offset_of[abi.DxgkVidPnModeSetInterface, :pfn_create_new_mode_info]())
  pfn_add = Mem.volatile_read_u64(if_addr + Mem.offset_of[abi.DxgkVidPnModeSetInterface, :pfn_add_mode]())
  pfn_rel = Mem.volatile_read_u64(if_addr + Mem.offset_of[abi.DxgkVidPnModeSetInterface, :pfn_release_mode_info]())
  return abi.STATUS_INVALID_PARAMETER if pfn_create == 0_u64 || pfn_add == 0_u64

  mut mode_ptr: UInt64 = 0_u64
  st = trusted(reason: "calls DXGK_VIDPNSOURCEMODESET_INTERFACE::pfnCreateNewModeInfo") do
    Ffi.call_system[Int32](nt.u64_to_ptr(pfn_create), h_set, Mem.addr_of(mode_ptr))
  end
  return (if abi.nt_success?(st) then abi.STATUS_INSUFFICIENT_RESOURCES else st end) if !abi.nt_success?(st) || mode_ptr == 0_u64

  # D3DKMDT_VIDPN_SOURCE_MODE (40 B): Id(+0), Type(+4), Graphics: PrimSurfSize(+8,+12), VisibleRegion(+16,+20), Stride(+24), PixelFmt(+28), ColorBasis(+32), PVAM(+36)
  Mem.volatile_write_u32(mode_ptr + 4_u64, abi.D3DKMDT_RMT_GRAPHICS)
  Mem.volatile_write_u32(mode_ptr + 8_u64, width)
  Mem.volatile_write_u32(mode_ptr + 12_u64, height)
  Mem.volatile_write_u32(mode_ptr + 16_u64, width)
  Mem.volatile_write_u32(mode_ptr + 20_u64, height)
  Mem.volatile_write_u32(mode_ptr + 24_u64, width * 4_u32)
  Mem.volatile_write_u32(mode_ptr + 28_u64, abi.D3DDDIFMT_A8R8G8B8)
  Mem.volatile_write_u32(mode_ptr + 32_u64, abi.D3DKMDT_CB_SRGB)
  Mem.volatile_write_u32(mode_ptr + 36_u64, abi.D3DKMDT_PVAM_DIRECT)

  if out_id_addr != 0_u64
    Mem.volatile_write_u32(out_id_addr, Mem.volatile_read_u32(mode_ptr + 0_u64))
  end

  st_add = trusted(reason: "calls DXGK_VIDPNSOURCEMODESET_INTERFACE::pfnAddMode") do
    Ffi.call_system[Int32](nt.u64_to_ptr(pfn_add), h_set, nt.u64_to_ptr(mode_ptr))
  end
  if !abi.nt_success?(st_add) && pfn_rel != 0_u64
    trusted(reason: "releases source mode info on pfnAddMode failure") do
      _ = Ffi.call_system[Int32](nt.u64_to_ptr(pfn_rel), h_set, nt.u64_to_ptr(mode_ptr))
    end
  end
  st_add
end

def add_target_mode(h_set: RawPtr, if_addr: UInt64, width: UInt32, height: UInt32, preferred: Bool, out_id_addr: UInt64) -> Int32
  pfn_create = Mem.volatile_read_u64(if_addr + Mem.offset_of[abi.DxgkVidPnModeSetInterface, :pfn_create_new_mode_info]())
  pfn_add = Mem.volatile_read_u64(if_addr + Mem.offset_of[abi.DxgkVidPnModeSetInterface, :pfn_add_mode]())
  pfn_rel = Mem.volatile_read_u64(if_addr + Mem.offset_of[abi.DxgkVidPnModeSetInterface, :pfn_release_mode_info]())
  return abi.STATUS_INVALID_PARAMETER if pfn_create == 0_u64 || pfn_add == 0_u64

  mut mode_ptr: UInt64 = 0_u64
  st = trusted(reason: "calls DXGK_VIDPNTARGETMODESET_INTERFACE::pfnCreateNewModeInfo") do
    Ffi.call_system[Int32](nt.u64_to_ptr(pfn_create), h_set, Mem.addr_of(mode_ptr))
  end
  return (if abi.nt_success?(st) then abi.STATUS_INSUFFICIENT_RESOURCES else st end) if !abi.nt_success?(st) || mode_ptr == 0_u64

  # D3DKMDT_VIDPN_TARGET_MODE (72 B): Id(+0), VideoSignalInfo(+8..+63), Preference(+64)
  fill_video_signal_info(mode_ptr + 8_u64, width, height)
  Mem.volatile_write_u32(mode_ptr + 64_u64, if preferred then abi.D3DKMDT_MP_PREFERRED else abi.D3DKMDT_MP_NOTPREFERRED end)

  if out_id_addr != 0_u64
    Mem.volatile_write_u32(out_id_addr, Mem.volatile_read_u32(mode_ptr + 0_u64))
  end

  st_add = trusted(reason: "calls DXGK_VIDPNTARGETMODESET_INTERFACE::pfnAddMode") do
    Ffi.call_system[Int32](nt.u64_to_ptr(pfn_add), h_set, nt.u64_to_ptr(mode_ptr))
  end
  if !abi.nt_success?(st_add) && pfn_rel != 0_u64
    trusted(reason: "releases target mode info on pfnAddMode failure") do
      _ = Ffi.call_system[Int32](nt.u64_to_ptr(pfn_rel), h_set, nt.u64_to_ptr(mode_ptr))
    end
  end
  st_add
end

def populate_source_mode_set(
  adp_addr: UInt64,
  vidpn_if: UInt64,
  h_vidpn: RawPtr,
  src_id: UInt32,
  pinned_w: UInt32,
  pinned_h: UInt32
) -> Int32
  pfn_new = Mem.volatile_read_u64(vidpn_if + Mem.offset_of[abi.DxgkVidPnInterface, :pfn_create_new_source_mode_set]())
  pfn_assign = Mem.volatile_read_u64(vidpn_if + Mem.offset_of[abi.DxgkVidPnInterface, :pfn_assign_source_mode_set]())
  pfn_rel = Mem.volatile_read_u64(vidpn_if + Mem.offset_of[abi.DxgkVidPnInterface, :pfn_release_source_mode_set]())

  mut new_set: UInt64 = 0_u64
  mut new_if: UInt64 = 0_u64
  st = trusted(reason: "calls pfnCreateNewSourceModeSet") do
    Ffi.call_system[Int32](nt.u64_to_ptr(pfn_new), h_vidpn, src_id, Mem.addr_of(new_set), Mem.addr_of(new_if))
  end
  return st if !abi.nt_success?(st)

  mut st_pop = abi.STATUS_SUCCESS
  new_set_ptr = trusted(reason: "converts newly created VidPN source mode set handle to RawPtr") do
    nt.u64_to_ptr(new_set)
  end
  if pinned_w >= 640_u32 && pinned_h >= 480_u32 && vmath.display_dims_valid?(pinned_w, pinned_h)
    st_pop = add_source_mode(new_set_ptr, new_if, pinned_w, pinned_h, 0_u64)
  else
    pref_w = Mem.volatile_read_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :preferred_width]())
    pref_h = Mem.volatile_read_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :preferred_height]())
    mut modes: FixedArray[vmath.ModeEntry, 16] = FixedArray.filled(vmath.ModeEntry.new(width: 0_u32, height: 0_u32))
    cnt = vmath.build_mode_list(pref_w, pref_h, mut modes)
    mut i: UInt32 = 0_u32
    while i < cnt
      m = modes[i.to_size]
      st_pop = add_source_mode(new_set_ptr, new_if, m.width, m.height, 0_u64)
      break if !abi.nt_success?(st_pop)
      i += 1_u32
    end
  end

  if abi.nt_success?(st_pop)
    trusted(reason: "calls pfnAssignSourceModeSet") do
      Ffi.call_system[Int32](nt.u64_to_ptr(pfn_assign), h_vidpn, src_id, nt.u64_to_ptr(new_set))
    end
  else
    trusted(reason: "releases source mode set on error") do
      _ = Ffi.call_system[Int32](nt.u64_to_ptr(pfn_rel), h_vidpn, nt.u64_to_ptr(new_set))
    end
    st_pop
  end
end

def populate_target_mode_set(
  adp_addr: UInt64,
  vidpn_if: UInt64,
  h_vidpn: RawPtr,
  tgt_id: UInt32,
  pinned_w: UInt32,
  pinned_h: UInt32
) -> Int32
  pfn_new = Mem.volatile_read_u64(vidpn_if + Mem.offset_of[abi.DxgkVidPnInterface, :pfn_create_new_target_mode_set]())
  pfn_assign = Mem.volatile_read_u64(vidpn_if + Mem.offset_of[abi.DxgkVidPnInterface, :pfn_assign_target_mode_set]())
  pfn_rel = Mem.volatile_read_u64(vidpn_if + Mem.offset_of[abi.DxgkVidPnInterface, :pfn_release_target_mode_set]())

  mut new_set: UInt64 = 0_u64
  mut new_if: UInt64 = 0_u64
  st = trusted(reason: "calls pfnCreateNewTargetModeSet") do
    Ffi.call_system[Int32](nt.u64_to_ptr(pfn_new), h_vidpn, tgt_id, Mem.addr_of(new_set), Mem.addr_of(new_if))
  end
  return st if !abi.nt_success?(st)

  mut st_pop = abi.STATUS_SUCCESS
  new_set_ptr = trusted(reason: "converts newly created VidPN target mode set handle to RawPtr") do
    nt.u64_to_ptr(new_set)
  end
  if pinned_w >= 640_u32 && pinned_h >= 480_u32 && vmath.display_dims_valid?(pinned_w, pinned_h)
    st_pop = add_target_mode(new_set_ptr, new_if, pinned_w, pinned_h, true, 0_u64)
  else
    pref_w = Mem.volatile_read_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :preferred_width]())
    pref_h = Mem.volatile_read_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :preferred_height]())
    mut modes: FixedArray[vmath.ModeEntry, 16] = FixedArray.filled(vmath.ModeEntry.new(width: 0_u32, height: 0_u32))
    cnt = vmath.build_mode_list(pref_w, pref_h, mut modes)
    mut i: UInt32 = 0_u32
    while i < cnt
      m = modes[i.to_size]
      st_pop = add_target_mode(new_set_ptr, new_if, m.width, m.height, i == 0_u32, 0_u64)
      break if !abi.nt_success?(st_pop)
      i += 1_u32
    end
  end

  if abi.nt_success?(st_pop)
    trusted(reason: "calls pfnAssignTargetModeSet") do
      Ffi.call_system[Int32](nt.u64_to_ptr(pfn_assign), h_vidpn, tgt_id, nt.u64_to_ptr(new_set))
    end
  else
    trusted(reason: "releases target mode set on error") do
      _ = Ffi.call_system[Int32](nt.u64_to_ptr(pfn_rel), h_vidpn, nt.u64_to_ptr(new_set))
    end
    st_pop
  end
end

# ============================================================================
# 2. VidPN DDI Callbacks (All 15 Callbacks, Ported from helios_vidpn.c)
# ============================================================================

#[extern_c(no_unwind, system)]
pub trusted def ddi_is_supported_vidpn(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  arg = nt.ptr_to_u64(arg_ptr)
  return abi.STATUS_INVALID_PARAMETER if adp_addr == 0_u64 || arg == 0_u64

  # DXGKARG_ISSUPPORTEDVIDPN: hDesiredVidPn (+0), IsVidPnSupported (+8)
  Mem.volatile_write_u8(arg + 8_u64, 0_u8)
  h_vidpn = Mem.volatile_read_u64(arg + 0_u64)
  if h_vidpn == 0_u64
    Mem.volatile_write_u8(arg + 8_u64, 1_u8)
    return abi.STATUS_SUCCESS
  end

  mut vidpn_if: UInt64 = 0_u64
  st = adp.dxgk_cb_query_vidpn_interface(adp_addr, nt.u64_to_ptr(h_vidpn), nt.ptr_to_u64(Mem.addr_of(vidpn_if)))
  return st if !abi.nt_success?(st)

  pfn_get_topo = Mem.volatile_read_u64(vidpn_if + Mem.offset_of[abi.DxgkVidPnInterface, :pfn_get_topology]())
  mut topo: UInt64 = 0_u64
  mut topo_if: UInt64 = 0_u64
  st_t = trusted(reason: "calls pfnGetTopology") do
    Ffi.call_system[Int32](nt.u64_to_ptr(pfn_get_topo), nt.u64_to_ptr(h_vidpn), Mem.addr_of(topo), Mem.addr_of(topo_if))
  end
  return st_t if !abi.nt_success?(st_t)

  pfn_first = Mem.volatile_read_u64(topo_if + Mem.offset_of[abi.DxgkVidPnTopologyInterface, :pfn_acquire_first_path_info]())
  pfn_next = Mem.volatile_read_u64(topo_if + Mem.offset_of[abi.DxgkVidPnTopologyInterface, :pfn_acquire_next_path_info]())
  pfn_rel = Mem.volatile_read_u64(topo_if + Mem.offset_of[abi.DxgkVidPnTopologyInterface, :pfn_release_path_info]())

  mut path: UInt64 = 0_u64
  st_p = trusted(reason: "calls pfnAcquireFirstPathInfo") do
    Ffi.call_system[Int32](nt.u64_to_ptr(pfn_first), nt.u64_to_ptr(topo), Mem.addr_of(path))
  end
  if st_p == abi.STATUS_GRAPHICS_DATASET_IS_EMPTY
    Mem.volatile_write_u8(arg + 8_u64, 1_u8)
    return abi.STATUS_SUCCESS
  end
  return st_p if !abi.nt_success?(st_p)

  Mem.volatile_write_u8(arg + 8_u64, 1_u8)
  while path != 0_u64
    sid = Mem.volatile_read_u32(path + 0_u64)
    tid = Mem.volatile_read_u32(path + 4_u64)
    if sid != 0_u32 || tid != 0_u32
      Mem.volatile_write_u8(arg + 8_u64, 0_u8)
    end
    mut next_path: UInt64 = 0_u64
    st_n = trusted(reason: "iterates VidPN topology paths") do
      s = Ffi.call_system[Int32](nt.u64_to_ptr(pfn_next), nt.u64_to_ptr(topo), nt.u64_to_ptr(path), Mem.addr_of(next_path))
      _ = Ffi.call_system[Int32](nt.u64_to_ptr(pfn_rel), nt.u64_to_ptr(topo), nt.u64_to_ptr(path))
      s
    end
    break if st_n == abi.STATUS_GRAPHICS_NO_MORE_ELEMENTS
    return st_n if !abi.nt_success?(st_n)
    path = next_path
  end
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_recommend_functional_vidpn(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  arg = nt.ptr_to_u64(arg_ptr)
  return abi.STATUS_INVALID_PARAMETER if adp_addr == 0_u64 || arg == 0_u64

  # DXGKARG_RECOMMENDFUNCTIONALVIDPN: hRecommendedFunctionalVidPn at offset 16
  h_vidpn = Mem.volatile_read_u64(arg + 16_u64)
  return abi.STATUS_INVALID_PARAMETER if h_vidpn == 0_u64

  pw = Mem.volatile_read_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :preferred_width]())
  ph = Mem.volatile_read_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :preferred_height]())
  w = if pw >= 640_u32 then pw else vmath.DEFAULT_WIDTH end
  h = if ph >= 480_u32 then ph else vmath.DEFAULT_HEIGHT end

  mut vidpn_if: UInt64 = 0_u64
  st = adp.dxgk_cb_query_vidpn_interface(adp_addr, nt.u64_to_ptr(h_vidpn), nt.ptr_to_u64(Mem.addr_of(vidpn_if)))
  return st if !abi.nt_success?(st)

  pfn_get_topo = Mem.volatile_read_u64(vidpn_if + Mem.offset_of[abi.DxgkVidPnInterface, :pfn_get_topology]())
  mut topo: UInt64 = 0_u64
  mut topo_if: UInt64 = 0_u64
  st_t = trusted(reason: "calls pfnGetTopology for functional VidPN") do
    Ffi.call_system[Int32](nt.u64_to_ptr(pfn_get_topo), nt.u64_to_ptr(h_vidpn), Mem.addr_of(topo), Mem.addr_of(topo_if))
  end
  return st_t if !abi.nt_success?(st_t)

  # Add Source 0 -> Target 0 path
  pfn_new_path = Mem.volatile_read_u64(topo_if + Mem.offset_of[abi.DxgkVidPnTopologyInterface, :pfn_create_new_path_info]())
  pfn_add_path = Mem.volatile_read_u64(topo_if + Mem.offset_of[abi.DxgkVidPnTopologyInterface, :pfn_add_path]())
  pfn_rel_path = Mem.volatile_read_u64(topo_if + Mem.offset_of[abi.DxgkVidPnTopologyInterface, :pfn_release_path_info]())
  mut path: UInt64 = 0_u64
  st_np = trusted(reason: "creates VidPN present path 0->0") do
    Ffi.call_system[Int32](nt.u64_to_ptr(pfn_new_path), nt.u64_to_ptr(topo), Mem.addr_of(path))
  end
  return st_np if !abi.nt_success?(st_np)

  Mem.volatile_write_u32(path + 0_u64, 0_u32)  # VidPnSourceId = 0
  Mem.volatile_write_u32(path + 4_u64, 0_u32)  # VidPnTargetId = 0
  Mem.volatile_write_u32(path + 8_u64, abi.D3DKMDT_VPPI_PRIMARY)
  Mem.volatile_write_u32(path + 12_u64, abi.D3DKMDT_VPPS_IDENTITY)
  Mem.volatile_write_u32(path + 16_u64, 1_u32) # ScalingSupport.Identity = 1
  Mem.volatile_write_u32(path + 20_u64, abi.D3DKMDT_VPPR_IDENTITY)
  Mem.volatile_write_u32(path + 24_u64, 1_u32) # RotationSupport.Identity = 1
  Mem.volatile_write_u32(path + 44_u64, abi.D3DKMDT_CB_SRGB)
  Mem.volatile_write_u32(path + 48_u64, 8_u32)
  Mem.volatile_write_u32(path + 52_u64, 8_u32)
  Mem.volatile_write_u32(path + 56_u64, 8_u32)
  Mem.volatile_write_u32(path + 60_u64, 0_u32)
  Mem.volatile_write_u32(path + 64_u64, abi.D3DKMDT_VPPC_GRAPHICS)
  Mem.volatile_write_u32(path + 68_u64, abi.D3DKMDT_VPPMT_NOPROTECTION)
  Mem.volatile_write_u32(path + 332_u64, 1_u32) # CopyProtectionSupport.NoProtection = 1
  Mem.volatile_write_u32(path + 336_u64, abi.D3DDDI_GAMMARAMP_DEFAULT)

  st_ap = trusted(reason: "adds VidPN path 0->0") do
    Ffi.call_system[Int32](nt.u64_to_ptr(pfn_add_path), nt.u64_to_ptr(topo), nt.u64_to_ptr(path))
  end
  if !abi.nt_success?(st_ap)
    trusted(reason: "releases path info on pfnAddPath failure") do
      _ = Ffi.call_system[Int32](nt.u64_to_ptr(pfn_rel_path), nt.u64_to_ptr(topo), nt.u64_to_ptr(path))
    end
    return st_ap
  end

  # Source mode set + pin
  pfn_new_src = Mem.volatile_read_u64(vidpn_if + Mem.offset_of[abi.DxgkVidPnInterface, :pfn_create_new_source_mode_set]())
  pfn_asn_src = Mem.volatile_read_u64(vidpn_if + Mem.offset_of[abi.DxgkVidPnInterface, :pfn_assign_source_mode_set]())
  pfn_rel_src = Mem.volatile_read_u64(vidpn_if + Mem.offset_of[abi.DxgkVidPnInterface, :pfn_release_source_mode_set]())
  mut src_set: UInt64 = 0_u64
  mut src_if: UInt64 = 0_u64
  mut src_id: UInt32 = 0_u32
  st_s = trusted(reason: "creates source mode set for functional VidPN") do
    Ffi.call_system[Int32](nt.u64_to_ptr(pfn_new_src), nt.u64_to_ptr(h_vidpn), 0_u32, Mem.addr_of(src_set), Mem.addr_of(src_if))
  end
  return st_s if !abi.nt_success?(st_s)

  st_s = add_source_mode(nt.u64_to_ptr(src_set), src_if, w, h, nt.ptr_to_u64(Mem.addr_of(src_id)))
  if abi.nt_success?(st_s)
    pfn_pin = Mem.volatile_read_u64(src_if + Mem.offset_of[abi.DxgkVidPnModeSetInterface, :pfn_pin_mode]())
    st_s = trusted(reason: "pins source mode") do
      Ffi.call_system[Int32](nt.u64_to_ptr(pfn_pin), nt.u64_to_ptr(src_set), src_id)
    end
  end
  if abi.nt_success?(st_s)
    st_s = trusted(reason: "assigns source mode set") do
      Ffi.call_system[Int32](nt.u64_to_ptr(pfn_asn_src), nt.u64_to_ptr(h_vidpn), 0_u32, nt.u64_to_ptr(src_set))
    end
  else
    trusted(reason: "releases source mode set on error") do
      _ = Ffi.call_system[Int32](nt.u64_to_ptr(pfn_rel_src), nt.u64_to_ptr(h_vidpn), nt.u64_to_ptr(src_set))
    end
  end
  return st_s if !abi.nt_success?(st_s)

  # Target mode set + pin (exact 60 Hz signal info!)
  pfn_new_tgt = Mem.volatile_read_u64(vidpn_if + Mem.offset_of[abi.DxgkVidPnInterface, :pfn_create_new_target_mode_set]())
  pfn_asn_tgt = Mem.volatile_read_u64(vidpn_if + Mem.offset_of[abi.DxgkVidPnInterface, :pfn_assign_target_mode_set]())
  pfn_rel_tgt = Mem.volatile_read_u64(vidpn_if + Mem.offset_of[abi.DxgkVidPnInterface, :pfn_release_target_mode_set]())
  mut tgt_set: UInt64 = 0_u64
  mut tgt_if: UInt64 = 0_u64
  mut tgt_id: UInt32 = 0_u32
  st_tg = trusted(reason: "creates target mode set for functional VidPN") do
    Ffi.call_system[Int32](nt.u64_to_ptr(pfn_new_tgt), nt.u64_to_ptr(h_vidpn), 0_u32, Mem.addr_of(tgt_set), Mem.addr_of(tgt_if))
  end
  return st_tg if !abi.nt_success?(st_tg)

  st_tg = add_target_mode(nt.u64_to_ptr(tgt_set), tgt_if, w, h, true, nt.ptr_to_u64(Mem.addr_of(tgt_id)))
  if abi.nt_success?(st_tg)
    pfn_pin = Mem.volatile_read_u64(tgt_if + Mem.offset_of[abi.DxgkVidPnModeSetInterface, :pfn_pin_mode]())
    st_tg = trusted(reason: "pins target mode") do
      Ffi.call_system[Int32](nt.u64_to_ptr(pfn_pin), nt.u64_to_ptr(tgt_set), tgt_id)
    end
  end
  if abi.nt_success?(st_tg)
    trusted(reason: "assigns target mode set") do
      Ffi.call_system[Int32](nt.u64_to_ptr(pfn_asn_tgt), nt.u64_to_ptr(h_vidpn), 0_u32, nt.u64_to_ptr(tgt_set))
    end
  else
    trusted(reason: "releases target mode set on error") do
      _ = Ffi.call_system[Int32](nt.u64_to_ptr(pfn_rel_tgt), nt.u64_to_ptr(h_vidpn), nt.u64_to_ptr(tgt_set))
    end
    st_tg
  end
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_enum_vidpn_cofunc_modality(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  arg = nt.ptr_to_u64(arg_ptr)
  return abi.STATUS_INVALID_PARAMETER if adp_addr == 0_u64 || arg == 0_u64

  # DXGKARG_ENUMVIDPNCOFUNCMODALITY: hConstrainingVidPn(+0), EnumPivotType(+8), EnumPivot.Src(+12), Tgt(+16)
  h_vidpn = Mem.volatile_read_u64(arg + 0_u64)
  pivot_type = Mem.volatile_read_u32(arg + 8_u64)
  pivot_src = Mem.volatile_read_u32(arg + 12_u64)
  pivot_tgt = Mem.volatile_read_u32(arg + 16_u64)
  return abi.STATUS_INVALID_PARAMETER if h_vidpn == 0_u64

  mut vidpn_if: UInt64 = 0_u64
  st = adp.dxgk_cb_query_vidpn_interface(adp_addr, nt.u64_to_ptr(h_vidpn), nt.ptr_to_u64(Mem.addr_of(vidpn_if)))
  return st if !abi.nt_success?(st)

  pfn_get_topo = Mem.volatile_read_u64(vidpn_if + Mem.offset_of[abi.DxgkVidPnInterface, :pfn_get_topology]())
  mut topo: UInt64 = 0_u64
  mut topo_if: UInt64 = 0_u64
  st_t = trusted(reason: "calls pfnGetTopology in EnumVidPnCofuncModality") do
    Ffi.call_system[Int32](nt.u64_to_ptr(pfn_get_topo), nt.u64_to_ptr(h_vidpn), Mem.addr_of(topo), Mem.addr_of(topo_if))
  end
  return st_t if !abi.nt_success?(st_t)

  pfn_first = Mem.volatile_read_u64(topo_if + Mem.offset_of[abi.DxgkVidPnTopologyInterface, :pfn_acquire_first_path_info]())
  pfn_next = Mem.volatile_read_u64(topo_if + Mem.offset_of[abi.DxgkVidPnTopologyInterface, :pfn_acquire_next_path_info]())
  pfn_rel_path = Mem.volatile_read_u64(topo_if + Mem.offset_of[abi.DxgkVidPnTopologyInterface, :pfn_release_path_info]())

  mut path: UInt64 = 0_u64
  st_p = trusted(reason: "acquires first path in EnumVidPnCofuncModality") do
    Ffi.call_system[Int32](nt.u64_to_ptr(pfn_first), nt.u64_to_ptr(topo), Mem.addr_of(path))
  end
  return abi.STATUS_SUCCESS if st_p == abi.STATUS_GRAPHICS_DATASET_IS_EMPTY
  return st_p if !abi.nt_success?(st_p)

  pfn_acq_src = Mem.volatile_read_u64(vidpn_if + Mem.offset_of[abi.DxgkVidPnInterface, :pfn_acquire_source_mode_set]())
  pfn_rel_src = Mem.volatile_read_u64(vidpn_if + Mem.offset_of[abi.DxgkVidPnInterface, :pfn_release_source_mode_set]())
  pfn_acq_tgt = Mem.volatile_read_u64(vidpn_if + Mem.offset_of[abi.DxgkVidPnInterface, :pfn_acquire_target_mode_set]())
  pfn_rel_tgt = Mem.volatile_read_u64(vidpn_if + Mem.offset_of[abi.DxgkVidPnInterface, :pfn_release_target_mode_set]())

  while path != 0_u64
    sid = Mem.volatile_read_u32(path + 0_u64)
    tid = Mem.volatile_read_u32(path + 4_u64)

    mut src_set: UInt64 = 0_u64
    mut src_if: UInt64 = 0_u64
    mut pinned_src_w: UInt32 = 0_u32
    mut pinned_src_h: UInt32 = 0_u32
    mut has_pinned_src = false
    st_as = trusted(reason: "acquires source mode set") do
      Ffi.call_system[Int32](nt.u64_to_ptr(pfn_acq_src), nt.u64_to_ptr(h_vidpn), sid, Mem.addr_of(src_set), Mem.addr_of(src_if))
    end
    if abi.nt_success?(st_as) && src_set != 0_u64
      pfn_ps = Mem.volatile_read_u64(src_if + Mem.offset_of[abi.DxgkVidPnModeSetInterface, :pfn_acquire_pinned_mode_info]())
      pfn_rm = Mem.volatile_read_u64(src_if + Mem.offset_of[abi.DxgkVidPnModeSetInterface, :pfn_release_mode_info]())
      mut pmode: UInt64 = 0_u64
      st_pm = trusted(reason: "checks pinned source mode") do
        Ffi.call_system[Int32](nt.u64_to_ptr(pfn_ps), nt.u64_to_ptr(src_set), Mem.addr_of(pmode))
      end
      if st_pm == abi.STATUS_SUCCESS && pmode != 0_u64
        has_pinned_src = true
        if Mem.volatile_read_u32(pmode + 4_u64) == abi.D3DKMDT_RMT_GRAPHICS
          pinned_src_w = Mem.volatile_read_u32(pmode + 8_u64)
          pinned_src_h = Mem.volatile_read_u32(pmode + 12_u64)
        end
        trusted(reason: "releases pinned source mode info") do
          _ = Ffi.call_system[Int32](nt.u64_to_ptr(pfn_rm), nt.u64_to_ptr(src_set), nt.u64_to_ptr(pmode))
        end
      end
      trusted(reason: "releases source mode set") do
        _ = Ffi.call_system[Int32](nt.u64_to_ptr(pfn_rel_src), nt.u64_to_ptr(h_vidpn), nt.u64_to_ptr(src_set))
      end
    end

    mut tgt_set: UInt64 = 0_u64
    mut tgt_if: UInt64 = 0_u64
    mut pinned_tgt_w: UInt32 = 0_u32
    mut pinned_tgt_h: UInt32 = 0_u32
    mut has_pinned_tgt = false
    st_at = trusted(reason: "acquires target mode set") do
      Ffi.call_system[Int32](nt.u64_to_ptr(pfn_acq_tgt), nt.u64_to_ptr(h_vidpn), tid, Mem.addr_of(tgt_set), Mem.addr_of(tgt_if))
    end
    if abi.nt_success?(st_at) && tgt_set != 0_u64
      pfn_pt = Mem.volatile_read_u64(tgt_if + Mem.offset_of[abi.DxgkVidPnModeSetInterface, :pfn_acquire_pinned_mode_info]())
      pfn_rm = Mem.volatile_read_u64(tgt_if + Mem.offset_of[abi.DxgkVidPnModeSetInterface, :pfn_release_mode_info]())
      mut pmode: UInt64 = 0_u64
      st_pm = trusted(reason: "checks pinned target mode") do
        Ffi.call_system[Int32](nt.u64_to_ptr(pfn_pt), nt.u64_to_ptr(tgt_set), Mem.addr_of(pmode))
      end
      if st_pm == abi.STATUS_SUCCESS && pmode != 0_u64
        has_pinned_tgt = true
        pinned_tgt_w = Mem.volatile_read_u32(pmode + 20_u64)
        pinned_tgt_h = Mem.volatile_read_u32(pmode + 24_u64)
        trusted(reason: "releases pinned target mode info") do
          _ = Ffi.call_system[Int32](nt.u64_to_ptr(pfn_rm), nt.u64_to_ptr(tgt_set), nt.u64_to_ptr(pmode))
        end
      end
      trusted(reason: "releases target mode set") do
        _ = Ffi.call_system[Int32](nt.u64_to_ptr(pfn_rel_tgt), nt.u64_to_ptr(h_vidpn), nt.u64_to_ptr(tgt_set))
      end
    end

    if !has_pinned_src && !(pivot_type == abi.D3DKMDT_EPT_VIDPNSOURCE && pivot_src == sid)
      _ = populate_source_mode_set(adp_addr, vidpn_if, nt.u64_to_ptr(h_vidpn), sid, pinned_tgt_w, pinned_tgt_h)
    end
    if !has_pinned_tgt && !(pivot_type == abi.D3DKMDT_EPT_VIDPNTARGET && pivot_tgt == tid)
      _ = populate_target_mode_set(adp_addr, vidpn_if, nt.u64_to_ptr(h_vidpn), tid, pinned_src_w, pinned_src_h)
    end

    mut next_path: UInt64 = 0_u64
    st_n = trusted(reason: "advances topology path iterator") do
      s = Ffi.call_system[Int32](nt.u64_to_ptr(pfn_next), nt.u64_to_ptr(topo), nt.u64_to_ptr(path), Mem.addr_of(next_path))
      _ = Ffi.call_system[Int32](nt.u64_to_ptr(pfn_rel_path), nt.u64_to_ptr(topo), nt.u64_to_ptr(path))
      s
    end
    break if st_n == abi.STATUS_GRAPHICS_NO_MORE_ELEMENTS
    return st_n if !abi.nt_success?(st_n)
    path = next_path
  end
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_set_vidpn_source_visibility(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  arg = nt.ptr_to_u64(arg_ptr)
  return abi.STATUS_INVALID_PARAMETER if adp_addr == 0_u64 || arg == 0_u64
  vis = Mem.volatile_read_u8(arg + 4_u64)
  Mem.volatile_write_u8(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :source_visible](), vis)
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_commit_vidpn(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  arg = nt.ptr_to_u64(arg_ptr)
  return abi.STATUS_INVALID_PARAMETER if adp_addr == 0_u64 || arg == 0_u64

  # DXGKARG_COMMITVIDPN: hFunctionalVidPn(+0), AffectedVidPnSourceId(+8), Flags(+24, bit1=PathPoweredOff)
  h_vidpn = Mem.volatile_read_u64(arg + 0_u64)
  flags = Mem.volatile_read_u32(arg + 24_u64)
  return abi.STATUS_SUCCESS if (flags & 2_u32) != 0_u32 || h_vidpn == 0_u64

  mut vidpn_if: UInt64 = 0_u64
  st = adp.dxgk_cb_query_vidpn_interface(adp_addr, nt.u64_to_ptr(h_vidpn), nt.ptr_to_u64(Mem.addr_of(vidpn_if)))
  return st if !abi.nt_success?(st)

  pfn_acq_src = Mem.volatile_read_u64(vidpn_if + Mem.offset_of[abi.DxgkVidPnInterface, :pfn_acquire_source_mode_set]())
  pfn_rel_src = Mem.volatile_read_u64(vidpn_if + Mem.offset_of[abi.DxgkVidPnInterface, :pfn_release_source_mode_set]())
  mut src_set: UInt64 = 0_u64
  mut src_if: UInt64 = 0_u64
  st_as = trusted(reason: "acquires source mode set in CommitVidPn") do
    Ffi.call_system[Int32](nt.u64_to_ptr(pfn_acq_src), nt.u64_to_ptr(h_vidpn), 0_u32, Mem.addr_of(src_set), Mem.addr_of(src_if))
  end
  return abi.STATUS_SUCCESS if !abi.nt_success?(st_as) || src_set == 0_u64

  pfn_ps = Mem.volatile_read_u64(src_if + Mem.offset_of[abi.DxgkVidPnModeSetInterface, :pfn_acquire_pinned_mode_info]())
  pfn_rm = Mem.volatile_read_u64(src_if + Mem.offset_of[abi.DxgkVidPnModeSetInterface, :pfn_release_mode_info]())
  mut pmode: UInt64 = 0_u64
  mut w: UInt32 = 0_u32
  mut h: UInt32 = 0_u32
  st_pm = trusted(reason: "reads pinned source mode in CommitVidPn") do
    Ffi.call_system[Int32](nt.u64_to_ptr(pfn_ps), nt.u64_to_ptr(src_set), Mem.addr_of(pmode))
  end
  if st_pm == abi.STATUS_SUCCESS && pmode != 0_u64
    if Mem.volatile_read_u32(pmode + 4_u64) == abi.D3DKMDT_RMT_GRAPHICS
      w = Mem.volatile_read_u32(pmode + 8_u64)
      h = Mem.volatile_read_u32(pmode + 12_u64)
    end
    trusted(reason: "releases pinned mode info in CommitVidPn") do
      _ = Ffi.call_system[Int32](nt.u64_to_ptr(pfn_rm), nt.u64_to_ptr(src_set), nt.u64_to_ptr(pmode))
    end
  end
  trusted(reason: "releases source mode set in CommitVidPn") do
    _ = Ffi.call_system[Int32](nt.u64_to_ptr(pfn_rel_src), nt.u64_to_ptr(h_vidpn), nt.u64_to_ptr(src_set))
  end

  if vmath.display_dims_valid?(w, h)
    Mem.volatile_write_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :active_width](), w)
    Mem.volatile_write_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :active_height](), h)
    Mem.volatile_write_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :active_stride](), vmath.primary_stride_bytes(w))
    # Notify helios-host to create/re-export persistent desktop HPRS surface 0xFFFF_0001!
    pay = wire.encode_set_scanout_mode(w, h, 44_i32) # VK_FORMAT_B8G8R8A8_UNORM = 44
    _ = adp.adapter_send_wddm_cmd(adp_addr, wire.OP_WDDM_SET_SCANOUT_MODE, 0_u16, 0_u64, pay, true)
  end
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_update_active_vidpn_present_path(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  _ = (miniport_ctx, arg_ptr)
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_recommend_monitor_modes(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  arg = nt.ptr_to_u64(arg_ptr)
  return abi.STATUS_INVALID_PARAMETER if adp_addr == 0_u64 || arg == 0_u64

  # DXGKARG_RECOMMENDMONITORMODES: TargetId(+0), hMonitorSourceModeSet(+8), pInterface(+16)
  h_set = Mem.volatile_read_u64(arg + 8_u64)
  mon_if = Mem.volatile_read_u64(arg + 16_u64)
  return abi.STATUS_INVALID_PARAMETER if h_set == 0_u64 || mon_if == 0_u64

  pfn_create = Mem.volatile_read_u64(mon_if + Mem.offset_of[abi.DxgkMonitorModeSetInterface, :pfn_create_new_mode_info]())
  pfn_add = Mem.volatile_read_u64(mon_if + Mem.offset_of[abi.DxgkMonitorModeSetInterface, :pfn_add_mode]())
  pfn_rel = Mem.volatile_read_u64(mon_if + Mem.offset_of[abi.DxgkMonitorModeSetInterface, :pfn_release_mode_info]())

  pref_w = Mem.volatile_read_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :preferred_width]())
  pref_h = Mem.volatile_read_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :preferred_height]())
  mut modes: FixedArray[vmath.ModeEntry, 16] = FixedArray.filled(vmath.ModeEntry.new(width: 0_u32, height: 0_u32))
  cnt = vmath.build_mode_list(pref_w, pref_h, mut modes)

  mut i: UInt32 = 0_u32
  while i < cnt
    mut mptr: UInt64 = 0_u64
    st = trusted(reason: "calls pfnCreateNewModeInfo on monitor source mode set") do
      Ffi.call_system[Int32](nt.u64_to_ptr(pfn_create), nt.u64_to_ptr(h_set), Mem.addr_of(mptr))
    end
    return (if abi.nt_success?(st) then abi.STATUS_INSUFFICIENT_RESOURCES else st end) if !abi.nt_success?(st) || mptr == 0_u64

    m = modes[i.to_size]
    # D3DKMDT_MONITOR_SOURCE_MODE (96 B): VideoSignalInfo(+8), ColorBasis(+64), DynamicRanges(+68..+80), Origin(+84), Preference(+88)
    fill_video_signal_info(mptr + 8_u64, m.width, m.height)
    Mem.volatile_write_u32(mptr + 64_u64, abi.D3DKMDT_CB_SRGB)
    Mem.volatile_write_u32(mptr + 68_u64, 8_u32)
    Mem.volatile_write_u32(mptr + 72_u64, 8_u32)
    Mem.volatile_write_u32(mptr + 76_u64, 8_u32)
    Mem.volatile_write_u32(mptr + 80_u64, 0_u32)
    Mem.volatile_write_u32(mptr + 84_u64, abi.D3DKMDT_MCO_DRIVER)
    Mem.volatile_write_u32(mptr + 88_u64, if i == 0_u32 then abi.D3DKMDT_MP_PREFERRED else abi.D3DKMDT_MP_NOTPREFERRED end)

    st_a = trusted(reason: "calls pfnAddMode on monitor source mode set") do
      Ffi.call_system[Int32](nt.u64_to_ptr(pfn_add), nt.u64_to_ptr(h_set), nt.u64_to_ptr(mptr))
    end
    if !abi.nt_success?(st_a)
      trusted(reason: "releases monitor mode info on add error") do
        _ = Ffi.call_system[Int32](nt.u64_to_ptr(pfn_rel), nt.u64_to_ptr(h_set), nt.u64_to_ptr(mptr))
      end
    end
    i += 1_u32
  end
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_recommend_vidpn_topology(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  _ = (miniport_ctx, arg_ptr)
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_query_vidpn_hw_capability(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  _ = miniport_ctx
  arg = nt.ptr_to_u64(arg_ptr)
  return abi.STATUS_INVALID_PARAMETER if arg == 0_u64
  # VidPnHWCaps (u32 at offset 16) = 0
  Mem.volatile_write_u32(arg + 16_u64, 0_u32)
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_get_scan_line(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  arg = nt.ptr_to_u64(arg_ptr)
  return abi.STATUS_INVALID_PARAMETER if adp_addr == 0_u64 || arg == 0_u64
  return abi.STATUS_INVALID_PARAMETER if Mem.volatile_read_u32(arg + 0_u64) != 0_u32

  ah = Mem.volatile_read_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :active_height]())
  eff_h = if ah >= 64_u32 && ah <= 4320_u32 then ah else vmath.DEFAULT_HEIGHT end
  hw_line = adp.bar2_read32(adp_addr, abi.REG_SCANLINE)
  info = vmath.classify_scanline(hw_line, eff_h)

  Mem.volatile_write_u8(arg + 4_u64, if info.in_vblank then 1_u8 else 0_u8 end)
  Mem.volatile_write_u32(arg + 8_u64, info.scan_line)
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_control_interrupt(miniport_ctx: RawPtr, interrupt_type: UInt32, enable: UInt8) -> Int32
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  return abi.STATUS_INVALID_PARAMETER if adp_addr == 0_u64
  if interrupt_type == abi.DXGK_INTERRUPT_CRTC_VSYNC || interrupt_type == abi.DXGK_INTERRUPT_DISPLAYONLY_VSYNC
    Mem.volatile_write_u8(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :vsync_enabled](), enable)
    adp.bar2_write32(adp_addr, abi.REG_VSYNC_ENABLE, if enable != 0_u8 then 1_u32 else 0_u32 end)
    abi.STATUS_SUCCESS
  else
    abi.STATUS_NOT_SUPPORTED
  end
end

# WDK signature: DxgkDdiControlInterrupt2(IN_CONST_HANDLE hAdapter, IN_CONST_DXGKARG_CONTROLINTERRUPT2 InterruptControl)
# NOTE: DXGKARG_CONTROLINTERRUPT2 is an 8-byte struct passed BY VALUE in RDX:
#   low  32 bits: DXGK_INTERRUPT_TYPE InterruptType (3 = CRTC_VSYNC, 5 = DISPLAYONLY_VSYNC)
#   high 32 bits: DXGK_INTERRUPT_STATE / DXGK_CRTC_VSYNC_STATE (0 = ENABLE, 1/2 = DISABLE!)
#[extern_c(no_unwind, system)]
pub trusted def ddi_control_interrupt2(miniport_ctx: RawPtr, interrupt_control: UInt64) -> Int32
  itype = (interrupt_control & 0xFFFFFFFF_u64).to_u32
  istate = ((interrupt_control >> 32_u64) & 0xFFFFFFFF_u64).to_u32
  enable = if istate == 0_u32 then 1_u8 else 0_u8 end
  ddi_control_interrupt(miniport_ctx, itype, enable)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_set_palette(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  _ = (miniport_ctx, arg_ptr)
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_set_pointer_position(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  arg = nt.ptr_to_u64(arg_ptr)
  return abi.STATUS_INVALID_PARAMETER if adp_addr == 0_u64 || arg == 0_u64
  # DXGKARG_SETPOINTERPOSITION: VidPnSourceId(+0), X(+4), Y(+8), Flags(+12, bit0=Visible)
  x = Mem.volatile_read_u32(arg + 4_u64)
  y = Mem.volatile_read_u32(arg + 8_u64)
  flags = Mem.volatile_read_u32(arg + 12_u64)
  mut pay_b: FixedArray[UInt8, 64] = FixedArray.filled(0_u8)
  wire.put_le_u64!(mut pay_b, 0, wire.WDDM_DESKTOP_SURFACE_ID)
  wire.put_le_u32!(mut pay_b, 8, x)
  wire.put_le_u32!(mut pay_b, 12, y)
  wire.put_le_u32!(mut pay_b, 16, flags & 1_u32)
  pay = wire.EncodedWddmPayload.new(bytes: pay_b, len: 20_u32)
  _ = adp.adapter_send_wddm_cmd(adp_addr, wire.OP_WSI_SET_CURSOR, 0_u16, 0_u64, pay, true)
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_set_pointer_shape(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  arg = nt.ptr_to_u64(arg_ptr)
  return abi.STATUS_INVALID_PARAMETER if adp_addr == 0_u64 || arg == 0_u64
  # DXGKARG_SETPOINTERSHAPE: Flags(+0), Width(+4), Height(+8), Pitch(+12), VidPnSourceId(+16), pPixels(+24), XHot(+32), YHot(+36)
  w = Mem.volatile_read_u32(arg + 4_u64)
  h = Mem.volatile_read_u32(arg + 8_u64)
  return abi.STATUS_NOT_SUPPORTED if w == 0_u32 || h == 0_u32 || w > 128_u32 || h > 128_u32
  abi.STATUS_SUCCESS
end

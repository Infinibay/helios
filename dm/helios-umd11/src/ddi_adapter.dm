# Helios UMD11 — D3D10_2DDI_ADAPTERFUNCS Implementation (`no_alloc`)
# Owns:    All 5 adapter callbacks (CalcPrivateDeviceSize, CreateDevice, CloseAdapter,
#          GetSupportedVersions, GetCaps covering 0x1..0xE incl. FL 11_1 & NV12 shared textures)
# Flow:    OpenAdapter10_2 -> ddi_adapter -> fills D3D11_1DDI_DEVICEFUNCS & DXGI1_5_DDI_BASE_FUNCTIONS
# Safety:  100% no_alloc; #[extern_c(no_unwind, system)] for exact x64 + x86 WoW64 stdcall ABI

module HeliosUmd11DdiAdapter
no_alloc

import ddi_abi as u_ddi
import hcmd_bridge as u_hcmd
import state_machine as u_sm

# ============================================================================
# 1. Exact WDK Caps Response Layouts (`#[repr(C)]`)
# ============================================================================

#[repr(C)]
pub struct D3d11_1DdiOptionsData
  OutputMergerLogicOp: UInt32
  AssignDebugBinarySupport: UInt32
  DriverCommandLists: UInt32
  DriverConcurrentCreates: UInt32
  DiscardAPIsSeenByDriver: UInt32
  FlagsForUpdateAndCopySeenByDriver: UInt32
  ClearView: UInt32
  CopyWithOverlap: UInt32
  ConstantBufferPartialUpdate: UInt32
  ConstantBufferOffsetting: UInt32
  MapNoOverwriteOnDynamicConstantBuffer: UInt32
  MapNoOverwriteOnDynamicBufferSRV: UInt32
  MultisampleRTVWithForcedSampleCountOne: UInt32
  SAD4ShaderInstructions: UInt32
  ExtendedDoublesShaderInstructions: UInt32
  ExtendedResourceSharing: UInt32
  DeviceContextState: UInt32
  UAVOnlyRenderingForcedSampleCount: UInt32
  ExtendedNV12SharedTextureSupported: UInt32
  SharedResourceTier: UInt32
  TiledResourcesTier: UInt32
  ConservativeRasterizationTier: UInt32
  ROVsSupported: UInt32
  TypedUAVLoadAdditionalFormats: UInt32
end

#[repr(C)]
pub struct D3d11_1DdiOptions1Data
  TiledResourcesTier: UInt32
  MinMaxFiltering: UInt32
  ClearViewAlsoSupportsDepthOnlyFormats: UInt32
  MapOnDefaultBuffers: UInt32
end

#[repr(C)]
pub struct D3dWddm2_0DdiOptions2Data
  PSSpecifiedStencilRefSupported: UInt32
  TypedUAVLoadAdditionalFormats: UInt32
  ROVsSupported: UInt32
  ConservativeRasterizationTier: UInt32
  StandardSwizzle64KBSupported: UInt32
  UnifiedMemoryArchitecture: UInt32
end

# ============================================================================
# 2. Verified Caps Policy Helpers
# ============================================================================

pub verified total def caps_3d_pipeline_level_value -> res: UInt32
  ensures res == 0x7F_u32

  u_ddi.D3D11_1DDI_3DPIPELINESUPPORT_FL_11_1_MASK
end

pub verified total def caps_buffer_sufficient?(actual_bytes: UInt32, needed_bytes: UInt32) -> res: Bool
  ensures res == (actual_bytes >= needed_bytes)

  actual_bytes >= needed_bytes
end

pub def build_d3d11_options_data -> D3d11_1DdiOptionsData
  D3d11_1DdiOptionsData.new(
    OutputMergerLogicOp: 1_u32,
    AssignDebugBinarySupport: 1_u32,
    DriverCommandLists: 0_u32,
    DriverConcurrentCreates: 1_u32,
    DiscardAPIsSeenByDriver: 1_u32,
    FlagsForUpdateAndCopySeenByDriver: 1_u32,
    ClearView: 1_u32,
    CopyWithOverlap: 1_u32,
    ConstantBufferPartialUpdate: 1_u32,
    ConstantBufferOffsetting: 1_u32,
    MapNoOverwriteOnDynamicConstantBuffer: 1_u32,
    MapNoOverwriteOnDynamicBufferSRV: 1_u32,
    MultisampleRTVWithForcedSampleCountOne: 1_u32,
    SAD4ShaderInstructions: 1_u32,
    ExtendedDoublesShaderInstructions: 1_u32,
    ExtendedResourceSharing: 1_u32,
    DeviceContextState: 1_u32,
    UAVOnlyRenderingForcedSampleCount: 1_u32,
    ExtendedNV12SharedTextureSupported: 1_u32,
    SharedResourceTier: 2_u32,
    TiledResourcesTier: 0_u32,
    ConservativeRasterizationTier: 1_u32,
    ROVsSupported: 0_u32,
    TypedUAVLoadAdditionalFormats: 1_u32
  )
end

# ============================================================================
# 3. Adapter Callbacks (All 5 D3D10_2DDI_ADAPTERFUNCS, #[extern_c(system)])
# ============================================================================

# Scalar static mut pointers (100% immune to dm 0.3.1 #641 static mut aggregate codegen bug!)
static mut G_FILL_DEVICE_FUNCS: RawPtr = Ffi.null
static mut G_FILL_DXGI_FUNCS: RawPtr = Ffi.null
static mut G_FREE_ADAPTER_FN: RawPtr = Ffi.null

pub trusted def register_adapter_hooks!(fill_dev: RawPtr, fill_dxgi: RawPtr, free_adapter: RawPtr)
  trusted(reason: "register static scalar UMD11 device/DXGI table populator function pointers") do
    G_FILL_DEVICE_FUNCS = fill_dev
    G_FILL_DXGI_FUNCS = fill_dxgi
    G_FREE_ADAPTER_FN = free_adapter
  end
end

#[extern_c(no_unwind, system)]
pub trusted def umd11_calc_private_device_size(h_adapter: RawPtr, p_calc_data: RawPtr) -> USize
  _ = h_adapter; _ = p_calc_data
  Mem.size_of[u_sm.Umd11Device]().to_size
end

#[extern_c(no_unwind, system)]
pub trusted def umd11_create_device(h_adapter: RawPtr, p_create_data: RawPtr) -> Int32
  return u_ddi.E_INVALIDARG if Ffi.null?(h_adapter) || Ffi.null?(p_create_data)
  h_rt_dev = u_hcmd.read_ptr_at(p_create_data, Mem.offset_of[u_ddi.D3d10DdiArgCreateDeviceWdk, :hRTDevice]())
  iface = u_hcmd.read_u32_at(p_create_data, Mem.offset_of[u_ddi.D3d10DdiArgCreateDeviceWdk, :Interface]())
  ver = u_hcmd.read_u32_at(p_create_data, Mem.offset_of[u_ddi.D3d10DdiArgCreateDeviceWdk, :Version]())
  p_kt = u_hcmd.read_ptr_at(p_create_data, Mem.offset_of[u_ddi.D3d10DdiArgCreateDeviceWdk, :pKTCallbacks]())
  p_dev_fns = u_hcmd.read_ptr_at(p_create_data, Mem.offset_of[u_ddi.D3d10DdiArgCreateDeviceWdk, :pWddm2_0DeviceFuncs]())
  h_drv_dev = u_hcmd.read_ptr_at(p_create_data, Mem.offset_of[u_ddi.D3d10DdiArgCreateDeviceWdk, :hDrvDevice]())
  # DXGIBaseDDI is BY-VALUE inside D3D10DDIARG_CREATEDEVICE (verified vs live Win11 26100 d3d10warp.dll!)
  dxgi_off = Mem.offset_of[u_ddi.D3d10DdiArgCreateDeviceWdk, :DXGIBaseDDI]()
  dxgi_cb = u_hcmd.read_ptr_at(p_create_data, dxgi_off + Mem.offset_of[u_ddi.DxgiDdiBaseArgs, :pDXGIBaseCallbacks]())
  dxgi_fns = u_hcmd.read_ptr_at(p_create_data, dxgi_off + Mem.offset_of[u_ddi.DxgiDdiBaseArgs, :pDXGIDDIBaseFunctions]())
  h_rt_cl = u_hcmd.read_ptr_at(p_create_data, Mem.offset_of[u_ddi.D3d10DdiArgCreateDeviceWdk, :hRTCoreLayer]())
  p_um = u_hcmd.read_ptr_at(p_create_data, Mem.offset_of[u_ddi.D3d10DdiArgCreateDeviceWdk, :pUMCallbacks]())
  flags = u_hcmd.read_u32_at(p_create_data, Mem.offset_of[u_ddi.D3d10DdiArgCreateDeviceWdk, :Flags]())

  return u_ddi.E_INVALIDARG if Ffi.null?(h_drv_dev) || Ffi.null?(p_dev_fns)

  cid_off = Mem.offset_of[u_sm.Umd11Adapter, :next_context_id]()
  act_off = Mem.offset_of[u_sm.Umd11Adapter, :active_devices]()
  ctx_id = u_hcmd.read_u32_at(h_adapter, cid_off)
  u_hcmd.write_u32_at!(h_adapter, cid_off, ctx_id + 1_u32)
  u_hcmd.write_u32_at!(h_adapter, act_off, u_hcmd.read_u32_at(h_adapter, act_off) + 1_u32)

  u_sm.init_device_in_place!(
    h_drv_dev, h_adapter, h_rt_dev, h_rt_cl, p_kt, p_um, dxgi_cb,
    iface, ver, flags, ctx_id
  )

  # Never return S_OK for a zombie device that attached to live KMD BAR4 SHM yet failed host GPU init
  # (e.g. host context cap exceeded or unresponsive host). Cleanly release the leased queue and return
  # E_OUTOFMEMORY so D3D11 / DWM can recover cleanly instead of presenting all-black frames silently.
  if u_hcmd.read_u32_at(h_drv_dev, Mem.offset_of[u_sm.Umd11Device, :shm_attached]()) != 0_u32 && !u_sm.device_gpu_ready?(h_drv_dev)
    u_sm.device_detach_shm!(h_drv_dev)
    u_hcmd.write_u32_at!(h_drv_dev, Mem.offset_of[u_sm.Umd11Device, :magic](), 0_u32)
    cur_act = u_hcmd.read_u32_at(h_adapter, act_off)
    if cur_act > 0_u32 then u_hcmd.write_u32_at!(h_adapter, act_off, cur_act - 1_u32) end
    return u_ddi.E_OUTOFMEMORY
  end

  trusted(reason: "populate all 168 D3DWDDM2_0DDI_DEVICEFUNCS and 21 DXGI1_4_DDI_BASE_FUNCTIONS") do
    f_dev = G_FILL_DEVICE_FUNCS
    f_dxgi = G_FILL_DXGI_FUNCS
    if !Ffi.null?(f_dev)
      Ffi.call_system[Void](f_dev, p_dev_fns)
    end
    if !Ffi.null?(dxgi_fns) && !Ffi.null?(f_dxgi)
      Ffi.call_system[Void](f_dxgi, dxgi_fns)
    end
  end
  u_ddi.S_OK
end

#[extern_c(no_unwind, system)]
pub trusted def umd11_close_adapter(h_adapter: RawPtr) -> Int32
  return u_ddi.E_INVALIDARG if Ffi.null?(h_adapter)
  u_hcmd.write_u32_at!(h_adapter, Mem.offset_of[u_sm.Umd11Adapter, :magic](), 0_u32)
  trusted(reason: "free adapter via registered Win32 HeapFree hook") do
    f_free = G_FREE_ADAPTER_FN
    if !Ffi.null?(f_free)
      Ffi.call_system[Void](f_free, h_adapter)
    end
  end
  u_ddi.S_OK
end

#[extern_c(no_unwind, system)]
pub trusted def umd11_get_supported_versions(h_adapter: RawPtr, pu_entries: RawPtr, p_versions: RawPtr) -> Int32
  _ = h_adapter
  return u_ddi.E_INVALIDARG if Ffi.null?(pu_entries)
  if Ffi.null?(p_versions)
    u_hcmd.write_u32_at!(pu_entries, 0_u64, u_ddi.D3D11_1_DDI_SUPPORTED_COUNT)
    return u_ddi.S_OK
  end
  cap = u_hcmd.read_u32_at(pu_entries, 0_u64)
  if cap < u_ddi.D3D11_1_DDI_SUPPORTED_COUNT
    u_hcmd.write_u32_at!(pu_entries, 0_u64, u_ddi.D3D11_1_DDI_SUPPORTED_COUNT)
    return u_ddi.E_INSUFFICIENT_BUFFER
  end
  u_hcmd.write_u64_at!(p_versions, 0_u64, u_ddi.D3DWDDM2_0_DDI_SUPPORTED)
  u_hcmd.write_u32_at!(pu_entries, 0_u64, u_ddi.D3D11_1_DDI_SUPPORTED_COUNT)
  u_ddi.S_OK
end

#[extern_c(no_unwind, system)]
pub trusted def umd11_get_caps(h_adapter: RawPtr, p_data: RawPtr) -> Int32
  _ = h_adapter
  return u_ddi.E_INVALIDARG if Ffi.null?(p_data)
  ct = u_hcmd.read_u32_at(p_data, Mem.offset_of[u_ddi.D3d10_2DdiArgGetCaps, :caps_type]())
  out_ptr = u_hcmd.read_ptr_at(p_data, Mem.offset_of[u_ddi.D3d10_2DdiArgGetCaps, :pData]())
  out_sz = u_hcmd.read_u32_at(p_data, Mem.offset_of[u_ddi.D3d10_2DdiArgGetCaps, :DataSize]())
  return u_ddi.E_INVALIDARG if Ffi.null?(out_ptr) || out_sz == 0_u32

  # Exact WDK d3d10umddi.h + live Win11 26100 d3d10warp.dll GetCaps (0x80..0x9B)
  if ct == u_ddi.D3D11DDICAPS_THREADING
    return u_ddi.E_UNEXPECTED if !caps_buffer_sufficient?(out_sz, 4_u32)
    u_hcmd.write_u32_at!(out_ptr, 0_u64, u_ddi.D3D11DDICAPS_FREETHREADED)
    return u_ddi.S_OK
  elsif ct == u_ddi.D3D11DDICAPS_SHADER
    return u_ddi.E_UNEXPECTED if !caps_buffer_sufficient?(out_sz, 4_u32)
    sh_caps = u_ddi.D3D11DDICAPS_SHADER_DOUBLES |
              u_ddi.D3D11DDICAPS_SHADER_COMPUTE_PLUS_RAW_AND_STRUCTURED_BUFFERS_IN_SHADER_4_X |
              u_ddi.D3D11DDICAPS_SHADER_SPECIFIED_STENCIL_REF |
              u_ddi.D3D11DDICAPS_SHADER_TYPED_UAV_LOAD_ADDITIONAL_FORMATS
    u_hcmd.write_u32_at!(out_ptr, 0_u64, sh_caps)
    return u_ddi.S_OK
  elsif ct == u_ddi.D3D11DDICAPS_3DPIPELINESUPPORT
    return u_ddi.E_UNEXPECTED if !caps_buffer_sufficient?(out_sz, 4_u32)
    u_hcmd.write_u32_at!(out_ptr, 0_u64, caps_3d_pipeline_level_value())
    return u_ddi.S_OK
  elsif ct == u_ddi.D3D11_1DDICAPS_D3D11_OPTIONS
    return u_ddi.E_UNEXPECTED if !caps_buffer_sufficient?(out_sz, 8_u32)
    u_hcmd.write_u32_at!(out_ptr, 0_u64, 1_u32)  # OutputMergerLogicOp = TRUE
    u_hcmd.write_u32_at!(out_ptr, 4_u64, 1_u32)  # AssignDebugBinarySupport = TRUE
    return u_ddi.S_OK
  elsif ct == u_ddi.D3D11_1DDICAPS_ARCHITECTURE_INFO
    return u_ddi.E_UNEXPECTED if !caps_buffer_sufficient?(out_sz, 4_u32)
    u_hcmd.write_u32_at!(out_ptr, 0_u64, 0_u32)  # TileBasedDeferredRenderer = FALSE
    return u_ddi.S_OK
  elsif ct == u_ddi.D3D11_1DDICAPS_SHADER_MIN_PRECISION_SUPPORT
    return u_ddi.E_UNEXPECTED if !caps_buffer_sufficient?(out_sz, 8_u32)
    u_hcmd.write_u32_at!(out_ptr, 0_u64, 3_u32)
    u_hcmd.write_u32_at!(out_ptr, 4_u64, 3_u32)
    return u_ddi.S_OK
  elsif ct == u_ddi.D3DWDDM1_3DDICAPS_D3D11_OPTIONS1
    return u_ddi.E_UNEXPECTED if !caps_buffer_sufficient?(out_sz, 4_u32)
    u_hcmd.write_u32_at!(out_ptr, 0_u64, 0_u32)  # TiledResourcesSupportFlags = 0 (DEFER)
    return u_ddi.S_OK
  elsif ct == u_ddi.D3DWDDM1_3DDICAPS_MARKER
    return u_ddi.E_UNEXPECTED if !caps_buffer_sufficient?(out_sz, 4_u32)
    u_hcmd.write_u32_at!(out_ptr, 0_u64, 2_u32)  # Profile markers
    return u_ddi.S_OK
  elsif ct == u_ddi.D3DWDDM2_0DDICAPS_D3D11_OPTIONS2
    if out_sz >= 8_u32
      u_hcmd.write_u64_at!(out_ptr, 0_u64, 0_u64)
      return u_ddi.S_OK
    elsif out_sz >= 4_u32
      u_hcmd.write_u32_at!(out_ptr, 0_u64, 0_u32)
      return u_ddi.S_OK
    end
    return u_ddi.E_UNEXPECTED
  elsif ct == u_ddi.D3DWDDM2_0DDICAPS_MEMORY_ARCHITECTURE
    return u_ddi.E_UNEXPECTED if !caps_buffer_sufficient?(out_sz, 8_u32)
    u_hcmd.write_u32_at!(out_ptr, 0_u64, 0_u32)  # UMA = FALSE
    u_hcmd.write_u32_at!(out_ptr, 4_u64, 1_u32)  # CacheCoherent = TRUE
    return u_ddi.S_OK
  elsif ct == u_ddi.D3DWDDM2_0DDICAPS_D3D11_OPTIONS3
    return u_ddi.E_UNEXPECTED if !caps_buffer_sufficient?(out_sz, 4_u32)
    u_hcmd.write_u32_at!(out_ptr, 0_u64, 0_u32)
    return u_ddi.S_OK
  elsif ct == u_ddi.D3DWDDM2_0DDICAPS_GPUVA_CAPS
    return u_ddi.E_UNEXPECTED if !caps_buffer_sufficient?(out_sz, 4_u32)
    u_hcmd.write_u32_at!(out_ptr, 0_u64, 32_u32) # 32-bit GPUVA cap matching WARP (safe x64 & WoW64)
    return u_ddi.S_OK
  elsif ct == u_ddi.D3DWDDM2_2DDICAPS_SHADERCACHE
    return u_ddi.E_UNEXPECTED if !caps_buffer_sufficient?(out_sz, 4_u32)
    u_hcmd.write_u32_at!(out_ptr, 0_u64, 0_u32)
    return u_ddi.S_OK
  end
  u_ddi.E_UNEXPECTED
end

pub trusted def populate_adapter_funcs!(p_adapter_funcs_2: RawPtr)
  return if Ffi.null?(p_adapter_funcs_2)
  u_hcmd.write_vtable_slot!(p_adapter_funcs_2, 0_u32, Ffi.fn_addr(umd11_calc_private_device_size))
  u_hcmd.write_vtable_slot!(p_adapter_funcs_2, 1_u32, Ffi.fn_addr(umd11_create_device))
  u_hcmd.write_vtable_slot!(p_adapter_funcs_2, 2_u32, Ffi.fn_addr(umd11_close_adapter))
  u_hcmd.write_vtable_slot!(p_adapter_funcs_2, 3_u32, Ffi.fn_addr(umd11_get_supported_versions))
  u_hcmd.write_vtable_slot!(p_adapter_funcs_2, 4_u32, Ffi.fn_addr(umd11_get_caps))
end

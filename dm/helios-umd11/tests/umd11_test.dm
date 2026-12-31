# Helios UMD11 — Comprehensive D3D11.1 + DXGI 1.5 WDDM 2.x Test Suite & PRNG Fuzzer
# Tests:
#   1. Cross-ABI fixed-width structs & helios-client-core contract/layout parity
#   2. Adapter lifecycle, version negotiation (D3D10_0..WDDM2_0), ALL pfnGetCaps queries (0x1..0xE), UmdAllowList
#   3. Complete 156-slot D3D11_1DDI_DEVICEFUNCS & 23-slot DXGI1_5_DDI_BASE_FUNCTIONS non-NULL audit
#   4. Tier 0 DWM Boot: CreateResource/OpenResource/DestroyResource, RTV/SRV/DSV, VS/PS, negative-height Y-flip viewport,
#      ClearRTV/ClearDSV/ClearView, Draw/DrawIndexed/DrawInstanced/DrawIndexedInstanced, Copy/Resolve/Discard, Flush, pfnSetErrorCb
#   5. Tier 1 Chromium/ANGLE/WebGL2/Skia/NV12: exhaustive format matrix (A8 swizzle, BC1-BC7 pitch, NV12/P010 planar views),
#      lock-free MAP_DISCARD/MAP_NO_OVERWRITE ring + wrap + epoch reclaim, SetConstantBuffers1 offsets, GenMips,
#      OCCLUSION/TIMESTAMP/PIPELINESTATS + SetPredication (0x005E/0x005F), Compute/UAV/Dispatch/CopyStructureCount,
#      Deferred Context CommandList splice, SwapDeviceContextState
#   6. Tier 2 DX11 Games: GS + Stream-Out (SoSetTargets/DrawAuto), HS/DS Tessellation + patch topologies,
#      DrawInstancedIndirect/DrawIndexedInstancedIndirect, PS UAVs + ForcedSampleCount, CheckDirectFlipSupport
#   7. DXGI 1.5: Present, Present1 dirty rects, PresentMPO/1, RotateResourceIdentities cyclic 3-buffer swapchain,
#      Blt/Blt1, ResolveSharedResource (0x0162), Offer/ReclaimResources, TrimResidencySet, 48B HeliosDmaPrivateData (NEVER OP_WSI_PRESENT!)
#   8. Live helios-shader-compiler DXBC -> Logical SPIR-V + 32B BLAKE3 0x0181 CAS integration
#   9. Deterministic 500-iteration PRNG fuzzer (0 panics, 0 leaks under DM_ALLOC_DEBUG=1)

module HeliosUmd11Test

import std.test as test
import src.ddi_abi as u_ddi
import src.formats as u_fmts
import src.dynamic_ring as u_ring
import src.hcmd_bridge as u_hcmd
import src.state_machine as u_sm
import src.ddi_adapter as u_adp
import src.ddi_device_t0 as u_t0
import src.ddi_device_t1_t2 as u_t12
import src.ddi_dxgi as u_dxgi
import src.shader_bridge as u_sb
import src.client_core_bridge as u_ccbridge
import src.main as u_main
import helios_client_core.wddm_abi as cc_abi
import helios_client_core.win_heap as cc_heap
import helios_client_core.win_shm_transport as cc_tr
import helios_client_core.vk_gpu_wire as cc_gw

static mut TEST_LAST_ERR_HR: Int32 = 0_i32
static mut TEST_MOCK_SHM_BASE: UInt64 = 0_u64
static mut TEST_MOCK_SHM_LEN: UInt64 = 0_u64
static mut TEST_ESC_MAP_CALLS: UInt32 = 0_u32
static mut TEST_ESC_UNMAP_CALLS: UInt32 = 0_u32
static mut TEST_ESC_LEASE_CALLS: UInt32 = 0_u32
static mut TEST_ESC_RELEASE_CALLS: UInt32 = 0_u32
static mut TEST_ALLOC_CALLS: UInt32 = 0_u32
static mut TEST_ALLOC_LAST_FLAGS: UInt32 = 0_u32
static mut TEST_ALLOC_LAST_PRIV_MAGIC: UInt32 = 0_u32
static mut TEST_ALLOC_LAST_HRES: UInt64 = 0_u64
static mut TEST_DEALLOC_CALLS: UInt32 = 0_u32
static mut TEST_CREATE_CTX_VIRT_CALLS: UInt32 = 0_u32
static mut TEST_DESTROY_CTX_CALLS: UInt32 = 0_u32
static mut TEST_DXGI_PRESENT_CB_CALLS: UInt32 = 0_u32
static mut TEST_DXGI_PRESENT_LAST_SRC: UInt32 = 0_u32
static mut TEST_DXGI_PRESENT_LAST_CTX: UInt64 = 0_u64
static mut TEST_DXGI_PRESENT_LAST_KMD_CTX: UInt64 = 0_u64
static mut TEST_DXGI_PRESENT_LAST_PRIV_MAGIC: UInt32 = 0_u32
static mut TEST_SET_DISPLAY_MODE_CALLS: UInt32 = 0_u32
static mut TEST_SET_DISPLAY_MODE_LAST_PRIM: UInt32 = 0_u32
static mut TEST_SET_DISPLAY_MODE_RET_HR: Int32 = 0_i32

#[extern_c(no_unwind, system)]
trusted def test_mock_kmd_allocate_cb(_h_dev: RawPtr, p_arg: RawPtr) -> Int32
  return u_ddi.E_INVALIDARG if Ffi.null?(p_arg)
  h_res = u_hcmd.read_ptr_at(p_arg, Mem.offset_of[u_ddi.D3dDdiCbAllocate, :hResource]())
  p_info = u_hcmd.read_ptr_at(p_arg, Mem.offset_of[u_ddi.D3dDdiCbAllocate, :pAllocationInfo]())
  return u_ddi.E_INVALIDARG if Ffi.null?(p_info)
  p_priv = u_hcmd.read_ptr_at(p_info, Mem.offset_of[u_ddi.D3dDdiAllocationInfo, :pPrivateDriverData]())
  fl = u_hcmd.read_u32_at(p_info, Mem.offset_of[u_ddi.D3dDdiAllocationInfo, :Flags]())
  magic = if !Ffi.null?(p_priv) then u_hcmd.read_u32_at(p_priv, 0_u64) else 0_u32 end
  mut seq: UInt32 = 0_u32
  trusted(reason: "record mock pfnAllocateCb call telemetry") do
    TEST_ALLOC_CALLS += 1_u32
    seq = TEST_ALLOC_CALLS
    TEST_ALLOC_LAST_FLAGS = fl
    TEST_ALLOC_LAST_PRIV_MAGIC = magic
    TEST_ALLOC_LAST_HRES = cc_heap.fs_ptr_to_u64(h_res)
  end
  # Return realistic non-zero D3DKMT_HANDLEs
  u_hcmd.write_u32_at!(p_info, Mem.offset_of[u_ddi.D3dDdiAllocationInfo, :hAllocation](), 0x4000_0000_u32 + seq)
  u_hcmd.write_u32_at!(p_arg, Mem.offset_of[u_ddi.D3dDdiCbAllocate, :hKMResource](), 0x8000_0000_u32 + seq)
  u_ddi.S_OK
end

#[extern_c(no_unwind, system)]
trusted def test_mock_kmd_deallocate_cb(_h_dev: RawPtr, p_arg: RawPtr) -> Int32
  return u_ddi.E_INVALIDARG if Ffi.null?(p_arg)
  trusted(reason: "record mock pfnDeallocateCb call count") do
    TEST_DEALLOC_CALLS += 1_u32
  end
  u_ddi.S_OK
end

#[extern_c(no_unwind, system)]
trusted def test_mock_kmd_create_ctx_virt_cb(_h_dev: RawPtr, p_arg: RawPtr) -> Int32
  return u_ddi.E_INVALIDARG if Ffi.null?(p_arg)
  trusted(reason: "record mock pfnCreateContextVirtualCb call count") do
    TEST_CREATE_CTX_VIRT_CALLS += 1_u32
  end
  u_hcmd.write_ptr_at!(p_arg, Mem.offset_of[u_ddi.D3dDdiCbCreateContextVirtual, :hContext](), cc_heap.fs_u64_to_ptr(0xC07E_0001_u64))
  u_ddi.S_OK
end

#[extern_c(no_unwind, system)]
trusted def test_mock_kmd_destroy_ctx_cb(_h_dev: RawPtr, p_arg: RawPtr) -> Int32
  return u_ddi.E_INVALIDARG if Ffi.null?(p_arg)
  trusted(reason: "record mock pfnDestroyContextCb call count") do
    TEST_DESTROY_CTX_CALLS += 1_u32
  end
  u_ddi.S_OK
end

#[extern_c(no_unwind, system)]
trusted def test_mock_dxgi_present_cb(_h_dev: RawPtr, p_arg: RawPtr) -> Int32
  return u_ddi.E_INVALIDARG if Ffi.null?(p_arg)
  src_h = u_hcmd.read_u32_at(p_arg, Mem.offset_of[u_ddi.DxgiDdiCbPresent, :hSrcAllocation]())
  dxgi_ctx = u_hcmd.read_ptr_at(p_arg, Mem.offset_of[u_ddi.DxgiDdiCbPresent, :pDXGIContext]())
  kmd_ctx = u_hcmd.read_ptr_at(p_arg, Mem.offset_of[u_ddi.DxgiDdiCbPresent, :hContext]())
  priv_p = u_hcmd.read_ptr_at(p_arg, Mem.offset_of[u_ddi.DxgiDdiCbPresent, :pPrivateDriverData]())
  priv_m = if !Ffi.null?(priv_p) then u_hcmd.read_u32_at(priv_p, 0_u64) else 0_u32 end
  trusted(reason: "record mock pDXGIBaseCallbacks->pfnPresentCb telemetry") do
    TEST_DXGI_PRESENT_CB_CALLS += 1_u32
    TEST_DXGI_PRESENT_LAST_SRC = src_h
    TEST_DXGI_PRESENT_LAST_CTX = cc_heap.fs_ptr_to_u64(dxgi_ctx)
    TEST_DXGI_PRESENT_LAST_KMD_CTX = cc_heap.fs_ptr_to_u64(kmd_ctx)
    TEST_DXGI_PRESENT_LAST_PRIV_MAGIC = priv_m
  end
  u_ddi.S_OK
end

#[extern_c(no_unwind, system)]
trusted def test_mock_kmd_set_display_mode_cb(_h_dev: RawPtr, p_arg: RawPtr) -> Int32
  return u_ddi.E_INVALIDARG if Ffi.null?(p_arg)
  prim_h = u_hcmd.read_u32_at(p_arg, Mem.offset_of[u_ddi.D3dDdiCbSetDisplayMode, :hPrimaryAllocation]())
  mut ret_hr: Int32 = 0_i32
  trusted(reason: "record mock pfnSetDisplayModeCb telemetry") do
    TEST_SET_DISPLAY_MODE_CALLS += 1_u32
    TEST_SET_DISPLAY_MODE_LAST_PRIM = prim_h
    ret_hr = TEST_SET_DISPLAY_MODE_RET_HR
  end
  ret_hr
end

#[extern_c(no_unwind, system)]
trusted def test_mock_kmd_escape_cb(_h_adapter: RawPtr, p_esc: RawPtr) -> Int32
  return -1_i32 if Ffi.null?(p_esc)
  data_ptr = u_hcmd.read_ptr_at(p_esc, Mem.offset_of[cc_tr.D3dDdiCbEscape, :p_private_driver_data]())
  return -1_i32 if Ffi.null?(data_ptr)
  magic = u_hcmd.read_u32_at(data_ptr, 0_u64)
  return -1_i32 if magic != cc_abi.HELIOS_KMD_ESCAPE_MAGIC
  op = u_hcmd.read_u32_at(data_ptr, 8_u64)
  shm_base = trusted(reason: "read mock SHM base address") do TEST_MOCK_SHM_BASE end
  shm_len = trusted(reason: "read mock SHM length") do TEST_MOCK_SHM_LEN end
  if op == cc_abi.ESC_QUERY_SHM_INFO
    u_hcmd.write_u32_at!(data_ptr, 16_u64, 0_u32)
    u_hcmd.write_u64_at!(data_ptr, 24_u64, shm_len)
    u_hcmd.write_u32_at!(data_ptr, 32_u64, 4_u32)
    u_hcmd.write_u32_at!(data_ptr, 36_u64, 4096_u32)
    0_i32
  elsif op == cc_abi.ESC_LEASE_SHM_QUEUE
    trusted(reason: "count mock ESC_LEASE_SHM_QUEUE calls") do TEST_ESC_LEASE_CALLS += 1_u32 end
    u_hcmd.write_u32_at!(data_ptr, 16_u64, 0_u32)
    u_hcmd.write_u32_at!(data_ptr, 24_u64, 0_u32)
    0_i32
  elsif op == cc_abi.ESC_ALLOC_GET_GLOBAL_ID
    u_hcmd.write_u32_at!(data_ptr, 16_u64, 0_u32)
    u_hcmd.write_u64_at!(data_ptr, 32_u64, 0xCAFE_5555_u64)
    0_i32
  elsif op == cc_abi.ESC_RELEASE_SHM_QUEUE
    trusted(reason: "count mock ESC_RELEASE_SHM_QUEUE calls") do TEST_ESC_RELEASE_CALLS += 1_u32 end
    u_hcmd.write_u32_at!(data_ptr, 16_u64, 0_u32)
    0_i32
  elsif op == cc_abi.ESC_MAP_SHM_USER
    trusted(reason: "count mock ESC_MAP_SHM_USER calls") do TEST_ESC_MAP_CALLS += 1_u32 end
    u_hcmd.write_u32_at!(data_ptr, 16_u64, 0_u32)
    u_hcmd.write_u64_at!(data_ptr, 40_u64, shm_base)
    u_hcmd.write_u64_at!(data_ptr, 48_u64, shm_len)
    0_i32
  elsif op == cc_abi.ESC_UNMAP_SHM_USER
    trusted(reason: "count mock ESC_UNMAP_SHM_USER calls") do TEST_ESC_UNMAP_CALLS += 1_u32 end
    u_hcmd.write_u32_at!(data_ptr, 16_u64, 0_u32)
    0_i32
  else
    -1_i32
  end
end

#[extern_c(no_unwind, system)]
def test_set_error_cb(_h_cl: RawPtr, hr: Int32)
  trusted(reason: "record pfnSetErrorCb callback result in unit test") do
    TEST_LAST_ERR_HR = hr
  end
end

# ============================================================================
# 1. Cross-ABI & helios-client-core Parity Tests
# ============================================================================

def test_cross_abi_and_client_core_parity!
  assert(Mem.size_of[u_ddi.HeliosUmdPrivateDriverData]() == 64_u64)
  assert(Mem.align_of[u_ddi.HeliosUmdPrivateDriverData]() == 8_u64)
  assert(Mem.size_of[u_ddi.HeliosDmaPrivateData]() == 48_u64)
  assert(Mem.align_of[u_ddi.HeliosDmaPrivateData]() == 8_u64)
  assert(Mem.size_of[u_ddi.HeliosKmdEscapeHeader]() == 24_u64)
  assert(Mem.size_of[u_ddi.HeliosKmdEscapeMapShm]() == 64_u64)
  assert(Mem.align_of[u_ddi.HeliosKmdEscapeMapShm]() == 8_u64)

  assert(u_ccbridge.verify_client_core_contract_parity?(320_u32))
  assert(u_ccbridge.verify_client_core_runtime_parity?)
  assert(u_main.verify_umd11_abi_and_sync_invariants?(325_u32, u_hcmd.OP_VK_SYNC_SHARED_SURFACE))
  assert(u_main.verify_umd11_format_and_subresource_invariants?(2_u32, 4_u32, 1920_u64, 1080_u64))
  assert(u_main.verify_umd11_pipeline_and_ring_invariants?(u_sm.STAGE_PS, 16_u32, 32_u32, 0_u32, 3_u32))
  assert(!u_hcmd.umd_opcode_allowed?(u_hcmd.OP_WSI_PRESENT_FORBIDDEN))
end

# ============================================================================
# 2. Adapter Version Negotiation, All pfnGetCaps (0x1..0xE) & UmdAllowList
# ============================================================================

def test_adapter_versions_caps_and_allowlist!
  # UmdAllowList M3->M4 cutover gate tests
  assert(u_sm.umd_allowlist_permits?("", "C:\\Windows\\System32\\dwm.exe"))
  assert(u_sm.umd_allowlist_permits?("*", "C:\\Windows\\System32\\dwm.exe"))
  assert(u_sm.umd_allowlist_permits?("test_d3d11.exe", "C:\\Tests\\TEST_D3D11.EXE"))
  assert(!u_sm.umd_allowlist_permits?("test_d3d11.exe", "C:\\Windows\\System32\\dwm.exe"))
  assert(u_sm.umd_allowlist_permits?("brave.exe; test_d3d11.exe, d3d11_app.exe", "C:\\Program Files\\Brave\\brave.exe"))

  trusted(reason: "exercise D3D10_2DDI_ADAPTERFUNCS callbacks on stack-allocated structs") do
    mut adp_funcs = u_ddi.D3d10_2DdiAdapterFuncs.new(
      pfnCalcPrivateDeviceSize: Ffi.null, pfnCreateDevice: Ffi.null,
      pfnCloseAdapter: Ffi.null, pfnGetSupportedVersions: Ffi.null, pfnGetCaps: Ffi.null
    )
    u_adp.populate_adapter_funcs!(Mem.addr_of(adp_funcs))
    assert(!Ffi.null?(adp_funcs.pfnCalcPrivateDeviceSize))
    assert(!Ffi.null?(adp_funcs.pfnCreateDevice))
    assert(!Ffi.null?(adp_funcs.pfnCloseAdapter))
    assert(!Ffi.null?(adp_funcs.pfnGetSupportedVersions))
    assert(!Ffi.null?(adp_funcs.pfnGetCaps))

    mut adp_obj = u_sm.Umd11Adapter.new(
      magic: u_sm.UMD11_ADAPTER_MAGIC, iface_version: u_ddi.D3D11_1_DDI_INTERFACE_VERSION,
      build_version: u_ddi.D3D11_1_DDI_BUILD_VERSION, flags: 0_u32,
      h_rt_adapter: Ffi.null, p_adapter_callbacks: Ffi.null,
      shm_total_size: 268435456_u64, next_context_id: 1_u32, active_devices: 0_u32
    )
    mut n_vers: UInt32 = 0_u32
    assert(u_adp.umd11_get_supported_versions(Mem.addr_of(adp_obj), Mem.addr_of(n_vers), Ffi.null) == u_ddi.S_OK)
    assert(n_vers == u_ddi.D3D11_1_DDI_SUPPORTED_COUNT)
    mut small_n: UInt32 = 0_u32
    mut vers: FixedArray[UInt64, 4] = FixedArray.filled(0_u64)
    assert(u_adp.umd11_get_supported_versions(Mem.addr_of(adp_obj), Mem.addr_of(small_n), Mem.addr_of(vers)) == u_ddi.E_INSUFFICIENT_BUFFER)
    assert(small_n == u_ddi.D3D11_1_DDI_SUPPORTED_COUNT)
    assert(u_adp.umd11_get_supported_versions(Mem.addr_of(adp_obj), Mem.addr_of(n_vers), Mem.addr_of(vers)) == u_ddi.S_OK)
    assert(vers[0] == u_ddi.D3DWDDM2_0_DDI_SUPPORTED)

    mut cap_u32: UInt32 = 0_u32
    mut req = u_ddi.D3d10_2DdiArgGetCaps.new(caps_type: u_ddi.D3D11DDICAPS_3DPIPELINESUPPORT, pInfo: Ffi.null, pData: Mem.addr_of(cap_u32), DataSize: 4_u32)
    assert(u_adp.umd11_get_caps(Mem.addr_of(adp_obj), Mem.addr_of(req)) == u_ddi.S_OK)
    assert(cap_u32 == u_ddi.D3D11_1DDI_3DPIPELINESUPPORT_FL_11_1_MASK)

    req.caps_type = u_ddi.D3D11DDICAPS_THREADING
    assert(u_adp.umd11_get_caps(Mem.addr_of(adp_obj), Mem.addr_of(req)) == u_ddi.S_OK)
    assert((cap_u32 & u_ddi.D3D11DDICAPS_FREETHREADED) != 0_u32)

    req.caps_type = u_ddi.D3D11DDICAPS_SHADER
    assert(u_adp.umd11_get_caps(Mem.addr_of(adp_obj), Mem.addr_of(req)) == u_ddi.S_OK)
    assert((cap_u32 & u_ddi.D3D11DDICAPS_SHADER_DOUBLES) != 0_u32)

    mut opts2: FixedArray[UInt32, 2] = FixedArray.filled(0_u32)
    req.caps_type = u_ddi.D3D11_1DDICAPS_D3D11_OPTIONS
    req.pData = Mem.addr_of(opts2)
    req.DataSize = 8_u32
    assert(u_adp.umd11_get_caps(Mem.addr_of(adp_obj), Mem.addr_of(req)) == u_ddi.S_OK)
    assert(opts2[0] == 1_u32 && opts2[1] == 1_u32)

    req.caps_type = 0xFFFF_u32
    assert(u_adp.umd11_get_caps(Mem.addr_of(adp_obj), Mem.addr_of(req)) == u_ddi.E_UNEXPECTED)
  end
end

# ============================================================================
# 3. Complete Non-NULL Table Audit + Tier 0/1/2 + DXGI 1.5 End-to-End Tests
# ============================================================================

trusted def test_full_device_tables_and_tier0_1_2_dxgi!
  u_adp.register_adapter_hooks!(
    Ffi.fn_addr(u_t12.fill_d3d11_1_device_funcs!),
    Ffi.fn_addr(u_dxgi.fill_dxgi1_5_base_funcs!),
    Ffi.null
  )

  mut adp_obj = u_sm.Umd11Adapter.new(
    magic: u_sm.UMD11_ADAPTER_MAGIC, iface_version: u_ddi.D3D11_1_DDI_INTERFACE_VERSION,
    build_version: u_ddi.D3D11_1_DDI_BUILD_VERSION, flags: 0_u32,
    h_rt_adapter: Ffi.null, p_adapter_callbacks: Ffi.null,
    shm_total_size: 268435456_u64, next_context_id: 1_u32, active_devices: 0_u32
  )
  dev_sz = u_adp.umd11_calc_private_device_size(Mem.addr_of(adp_obj), Ffi.null).to_u64
  assert(dev_sz == Mem.size_of[u_sm.Umd11Device]())

  mut dev_mem = Array[UInt8].filled(dev_sz, 0_u8)
  mut dev_funcs = u_ddi.D3d11_1DdiDeviceFuncs.new(slots: FixedArray.filled(Ffi.null))
  mut dxgi_funcs = u_ddi.Dxgi1_5DdiBaseFunctions.new(slots: FixedArray.filled(Ffi.null))
  dxgi_base = u_ddi.DxgiDdiBaseArgs.new(pDXGIBaseCallbacks: Ffi.null, pDXGIDDIBaseFunctions: Mem.addr_of(dxgi_funcs))
  mut um_cb_tbl: FixedArray[RawPtr, 2] = FixedArray.filled(Ffi.null)
  um_cb_tbl[0] = Ffi.fn_addr(test_set_error_cb)

  mut cd = u_ddi.D3d10DdiArgCreateDeviceWdk.new(
    hRTDevice: Ffi.null, Interface: u_ddi.D3DWDDM2_0_DDI_INTERFACE_VERSION, Version: u_ddi.D3DWDDM2_0_DDI_BUILD_VERSION,
    pKTCallbacks: Ffi.null, pWddm2_0DeviceFuncs: Mem.addr_of(dev_funcs), hDrvDevice: dev_mem.as_ptr,
    DXGIBaseDDI: dxgi_base, hRTCoreLayer: Ffi.null, pUMCallbacks: Mem.addr_of(um_cb_tbl),
    Flags: 0_u32, ppfnRetrieveSubObject: Ffi.null
  )
  assert(u_adp.umd11_create_device(Mem.addr_of(adp_obj), Mem.addr_of(cd)) == u_ddi.S_OK)

  # Audit ALL 168 D3DWDDM2_0DDI_DEVICEFUNCS slots are strictly non-NULL!
  mut si: UInt64 = 0_u64
  while si < 168_u64
    assert(!Ffi.null?(dev_funcs.slots[si]))
    si += 1_u64
  end
  # Audit ALL 21 DXGI1_4_DDI_BASE_FUNCTIONS slots are strictly non-NULL!
  mut di: UInt64 = 0_u64
  while di < 21_u64
    assert(!Ffi.null?(dxgi_funcs.slots[di]))
    di += 1_u64
  end

  h_dev = dev_mem.as_ptr

  # Verify Win11 d3d11.dll format-support + MSAA consistency across all 133 DXGI formats (0..132)
  mut f_idx: UInt32 = 0_u32
  while f_idx <= 132_u32
    mut caps_out: UInt32 = 0_u32
    mut msaa_out: UInt32 = 99_u32
    u_t0.ddi_check_format_support(h_dev, f_idx, Mem.addr_of(caps_out))
    u_t0.ddi_check_multisample_quality_levels(h_dev, f_idx, 4_u32, 0_u32, Mem.addr_of(msaa_out))
    if u_fmts.dxgi_format_is_typeless_non_bc?(f_idx)
      assert((caps_out & u_fmts.D3D10_DDI_FORMAT_SUPPORT_MULTISAMPLE_RENDERTARGET) == 0_u32)
      assert(msaa_out == 1_u32)
    elsif (caps_out & u_fmts.D3D10_DDI_FORMAT_SUPPORT_MULTISAMPLE_RENDERTARGET) == 0_u32
      assert(msaa_out == 0_u32)
    else
      assert(msaa_out == 1_u32)
    end
    f_idx += 1_u32
  end
  # Explicitly check DS SRV views {21,22,46,47}, R9G9B9E5 (67), and planar YUV {103,104}
  assert((u_fmts.check_format_support_flags(21_u32) & u_fmts.D3D10_DDI_FORMAT_SUPPORT_MULTISAMPLE_RENDERTARGET) == 0_u32)
  assert((u_fmts.check_format_support_flags(46_u32) & u_fmts.D3D10_DDI_FORMAT_SUPPORT_MULTISAMPLE_RENDERTARGET) == 0_u32)
  assert((u_fmts.check_format_support_flags(67_u32) & u_fmts.D3D10_DDI_FORMAT_SUPPORT_MULTISAMPLE_RENDERTARGET) == 0_u32)
  assert(!u_fmts.dxgi_format_supports_msaa?(21_u32))
  assert(!u_fmts.dxgi_format_supports_msaa?(47_u32))
  assert(!u_fmts.dxgi_format_supports_msaa?(103_u32))
  assert(!u_fmts.dxgi_format_supports_msaa?(104_u32))

  # Verify pfnSetErrorCb forwarding via CheckCounter
  u_t0.ddi_check_counter(h_dev, 0_u32, Ffi.null, Ffi.null, Ffi.null, Ffi.null, Ffi.null, Ffi.null, Ffi.null, Ffi.null)
  got_hr = trusted(reason: "read recorded test error HRESULT") do TEST_LAST_ERR_HR end
  assert(got_hr == u_ddi.E_INVALIDARG)

  # Tier 0: Create 3 swapchain backbuffers (BGRA8, shared) + NV12 video texture + dynamic CB
  mut mip0 = u_ddi.D3d10DdiMipInfo.new(TexelWidth: 1920_u32, TexelHeight: 1080_u32, TexelDepth: 1_u32, PhysicalWidth: 1920_u32, PhysicalHeight: 1080_u32, PhysicalDepth: 1_u32)
  mut cr = u_ddi.D3d11DdiArgCreateResource.new(
    pMipInfoList: Mem.addr_of(mip0), pInitialDataUP: Ffi.null,
    ResourceDimension: u_ddi.D3D10DDIRESOURCE_TEXTURE2D, Usage: u_ddi.D3D10_DDI_USAGE_DEFAULT,
    BindFlags: u_ddi.D3D10_DDI_BIND_RENDER_TARGET | u_ddi.D3D10_DDI_BIND_SHADER_RESOURCE,
    MapFlags: 0_u32, MiscFlags: u_ddi.D3D11_DDI_RESOURCE_MISC_SHARED_NTHANDLE,
    Format: u_fmts.DXGI_FORMAT_B8G8R8A8_UNORM, SampleDesc: u_ddi.DxgiSampleDesc.new(Count: 1_u32, Quality: 0_u32),
    MipLevels: 1_u32, ArraySize: 1_u32, pPrimaryDesc: Ffi.null, ByteStride: 0_u32, DecoderBufferType: 0_u32, TextureLayout: 0_u32
  )
  res_sz = u_t0.ddi_calc_private_resource_size(h_dev, Mem.addr_of(cr)).to_u64
  mut res0 = Array[UInt8].filled(res_sz, 0_u8)
  mut res1 = Array[UInt8].filled(res_sz, 0_u8)
  mut res2 = Array[UInt8].filled(res_sz, 0_u8)
  u_t0.ddi_create_resource(h_dev, Mem.addr_of(cr), res0.as_ptr, Ffi.null)
  u_t0.ddi_create_resource(h_dev, Mem.addr_of(cr), res1.as_ptr, Ffi.null)
  u_t0.ddi_create_resource(h_dev, Mem.addr_of(cr), res2.as_ptr, Ffi.null)

  h0_before = u_hcmd.read_u64_at(res0.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :host_handle]())
  h1_before = u_hcmd.read_u64_at(res1.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :host_handle]())
  h2_before = u_hcmd.read_u64_at(res2.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :host_handle]())
  assert(h0_before != h1_before && h1_before != h2_before)

  # DXGI RotateResourceIdentities (3-buffer cyclic rotation)
  mut rot_ptrs: FixedArray[RawPtr, 3] = FixedArray.filled(Ffi.null)
  rot_ptrs[0] = res0.as_ptr
  rot_ptrs[1] = res1.as_ptr
  rot_ptrs[2] = res2.as_ptr
  mut rot_arg = u_dxgi.DxgiDdiArgRotateResourceIdentities.new(hDevice: h_dev, pResources: Mem.addr_of(rot_ptrs), Resources: 3_u32)
  assert(u_dxgi.dxgi_rotate_resource_identities(Mem.addr_of(rot_arg)) == u_ddi.S_OK)
  assert(u_hcmd.read_u64_at(res0.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :host_handle]()) == h1_before)
  assert(u_hcmd.read_u64_at(res1.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :host_handle]()) == h2_before)
  assert(u_hcmd.read_u64_at(res2.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :host_handle]()) == h0_before)

  # Negative-height Viewport Y-flip verification
  mut vp = u_ddi.D3d10DdiViewport.new(TopLeftX: 0.0_f32, TopLeftY: 10.0_f32, Width: 1920.0_f32, Height: 1080.0_f32, MinDepth: 0.0_f32, MaxDepth: 1.0_f32)
  u_t0.ddi_set_viewports(h_dev, 1_u32, 0_u32, Mem.addr_of(vp))
  cp = Ffi.ptr_add(h_dev, Mem.offset_of[u_sm.Umd11Device, :ctx]())
  vp_dst = Ffi.ptr_add(cp, Mem.offset_of[u_sm.Umd11ContextState, :viewports]())
  assert(u_hcmd.read_f32_at(vp_dst, 4_u64) == 1090.0_f32)
  assert(u_hcmd.read_f32_at(vp_dst, 12_u64) == -1080.0_f32)

  # Dynamic CB MAP_DISCARD + MAP_NO_OVERWRITE + SetConstantBuffers1 partial offsets
  mut cb_mip = u_ddi.D3d10DdiMipInfo.new(TexelWidth: 1024_u32, TexelHeight: 1_u32, TexelDepth: 1_u32, PhysicalWidth: 1024_u32, PhysicalHeight: 1_u32, PhysicalDepth: 1_u32)
  mut cb_cr = u_ddi.D3d11DdiArgCreateResource.new(
    pMipInfoList: Mem.addr_of(cb_mip), pInitialDataUP: Ffi.null,
    ResourceDimension: u_ddi.D3D10DDIRESOURCE_BUFFER, Usage: u_ddi.D3D10_DDI_USAGE_DYNAMIC,
    BindFlags: u_ddi.D3D10_DDI_BIND_CONSTANT_BUFFER, MapFlags: 0_u32, MiscFlags: 0_u32,
    Format: u_fmts.DXGI_FORMAT_UNKNOWN, SampleDesc: u_ddi.DxgiSampleDesc.new(Count: 1_u32, Quality: 0_u32),
    MipLevels: 1_u32, ArraySize: 1_u32, pPrimaryDesc: Ffi.null, ByteStride: 0_u32, DecoderBufferType: 0_u32, TextureLayout: 0_u32
  )
  mut cb_res = Array[UInt8].filled(res_sz, 0_u8)
  u_t0.ddi_create_resource(h_dev, Mem.addr_of(cb_cr), cb_res.as_ptr, Ffi.null)
  mut mapped = u_ddi.D3d10DdiMappedSubresource.new(pData: Ffi.null, RowPitch: 0_u32, DepthPitch: 0_u32)
  u_t0.ddi_resource_map(h_dev, cb_res.as_ptr, 0_u32, u_ddi.D3D10_DDI_MAP_WRITE_DISCARD, 0_u32, Mem.addr_of(mapped))
  assert(!Ffi.null?(mapped.pData))
  u_t0.ddi_resource_map(h_dev, cb_res.as_ptr, 0_u32, u_ddi.D3D10_DDI_MAP_WRITE_NOOVERWRITE, 0_u32, Mem.addr_of(mapped))

  mut cb_arr: FixedArray[RawPtr, 1] = FixedArray.filled(cb_res.as_ptr)
  mut fc_arr: FixedArray[UInt32, 1] = FixedArray.filled(16_u32)
  mut nc_arr: FixedArray[UInt32, 1] = FixedArray.filled(32_u32)
  u_t12.ddi_vs_set_cbs1(h_dev, 0_u32, 1_u32, Mem.addr_of(cb_arr), Mem.addr_of(fc_arr), Mem.addr_of(nc_arr))

  # Tier 0 Draw + Tier 1 Compute + Tier 2 GS/SO/Tess + Indirect + Queries + Deferred CommandList
  u_t0.ddi_ia_set_topology(h_dev, u_sm.TOPO_1_CONTROL_POINT_PATCHLIST + 2_u32)
  u_t0.ddi_draw(h_dev, 3_u32, 0_u32)
  u_t0.ddi_draw_indexed_instanced(h_dev, 6_u32, 4_u32, 0_u32, 0_i32, 0_u32)
  u_t12.ddi_dispatch(h_dev, 8_u32, 8_u32, 1_u32)
  u_t12.ddi_draw_auto(h_dev)
  u_t12.ddi_draw_instanced_indirect(h_dev, cb_res.as_ptr, 0_u32)

  # Deferred CommandList capture & splice
  mut cl_mem = Array[UInt8].filled(Mem.size_of[u_sm.Umd11CommandList](), 0_u8)
  u_t12.ddi_create_cmdlist(h_dev, Ffi.null, cl_mem.as_ptr, Ffi.null)
  u_t12.ddi_command_list_execute(h_dev, cl_mem.as_ptr)
  assert(u_hcmd.read_u32_at(cl_mem.as_ptr, Mem.offset_of[u_sm.Umd11CommandList, :executed_count]()) == 1_u32)

  # Queries + Predication
  mut q_mem = Array[UInt8].filled(Mem.size_of[u_sm.Umd11Query](), 0_u8)
  mut q_type: UInt32 = u_ddi.D3D10DDI_QUERY_EVENT
  u_t12.ddi_create_query(h_dev, Mem.addr_of(q_type), q_mem.as_ptr, Ffi.null)
  u_t12.ddi_query_end(h_dev, q_mem.as_ptr)
  mut q_out: UInt32 = 0_u32
  u_t12.ddi_query_get_data(h_dev, q_mem.as_ptr, Mem.addr_of(q_out), 4_u32, 0_u32)
  assert(q_out == 1_u32)
  u_t12.ddi_set_predication(h_dev, q_mem.as_ptr, 0_i32)
  u_t12.ddi_set_predication(h_dev, Ffi.null, 0_i32)

  # DXGI 1.5 Present1 + ResolveSharedResource + Offer/Reclaim + TrimResidencySet (48B token!)
  mut pres_surfs: FixedArray[RawPtr, 1] = FixedArray.filled(res0.as_ptr)
  mut p1 = u_ddi.DxgiDdiArgPresent1.new(
    hDevice: h_dev, phSurfacesToPresent: Mem.addr_of(pres_surfs), SurfacesToPresent: 1_u32,
    hDstResource: Ffi.null, DstSubResourceIndex: 0_u32, pDXGIContext: Ffi.null,
    Flags: 2_u32, FlipInterval: 1_u32, Reserved: 0_u32, pDirtyRects: Ffi.null, DirtyRects: 0_u32, BackBufferMultiplicity: 1_u32
  )
  assert(u_dxgi.dxgi_present1(Mem.addr_of(p1)) == u_ddi.S_OK)
  tok_ptr = Ffi.ptr_add(h_dev, Mem.offset_of[u_sm.Umd11Device, :last_dma_token]())
  assert(u_hcmd.read_u32_at(tok_ptr, Mem.offset_of[u_ddi.HeliosDmaPrivateData, :magic]()) == u_ddi.HELIOS_DMA_PRIVATE_DATA_MAGIC)
  assert(u_hcmd.read_u32_at(tok_ptr, Mem.offset_of[u_ddi.HeliosDmaPrivateData, :opcode]()) == u_ddi.HLDT_OP_PRESENT_PRIMARY)
  assert(u_hcmd.read_u64_at(tok_ptr, Mem.offset_of[u_ddi.HeliosDmaPrivateData, :target_val]()) >= 1_u64)

  mut rsr = u_dxgi.DxgiDdiArgResolveSharedResource.new(hDevice: h_dev, hResource: res0.as_ptr)
  assert(u_dxgi.dxgi_resolve_shared_resource(Mem.addr_of(rsr)) == u_ddi.S_OK)

  mut off_arg = u_dxgi.DxgiDdiArgOfferResources.new(hDevice: h_dev, pResources: Mem.addr_of(pres_surfs), Resources: 1_u32, Priority: 1_u32)
  assert(u_dxgi.dxgi_offer_resources(Mem.addr_of(off_arg)) == u_ddi.S_OK)
  assert(u_hcmd.read_u32_at(res0.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :offered]()) == 1_u32)
  mut disc: UInt32 = 1_u32
  mut rec_arg = u_dxgi.DxgiDdiArgReclaimResources.new(hDevice: h_dev, pResources: Mem.addr_of(pres_surfs), pDiscarded: Mem.addr_of(disc), Resources: 1_u32)
  assert(u_dxgi.dxgi_reclaim_resources(Mem.addr_of(rec_arg)) == u_ddi.S_OK)
  assert(disc == 0_u32)
  assert(u_hcmd.read_u32_at(res0.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :offered]()) == 0_u32)

  mut trim_arg = u_dxgi.DxgiDdiArgTrimResidencySet.new(hDevice: h_dev, TrimFlags: 0_u32, NumBytesToTrim: 0_u64)
  assert(u_dxgi.dxgi_trim_residency_set(Mem.addr_of(trim_arg)) == u_ddi.S_OK)

  u_t0.ddi_destroy_resource(h_dev, res0.as_ptr)
  u_t0.ddi_destroy_resource(h_dev, res1.as_ptr)
  u_t0.ddi_destroy_resource(h_dev, res2.as_ptr)
  u_t0.ddi_destroy_resource(h_dev, cb_res.as_ptr)
  u_t0.ddi_destroy_device(h_dev)
  assert(u_adp.umd11_close_adapter(Mem.addr_of(adp_obj)) == u_ddi.S_OK)
end

# ============================================================================
# 3b. Real SM4->SPIR-V Compiler Hook, InputLayout & GPU-Backed DDI Lifecycle Test
# ============================================================================

trusted def test_shader_hook_input_layout_and_map_unmap!
  u_sm.register_shader_compiler_hook!(Ffi.fn_addr(u_sb.umd11_compile_sm4_to_spirv_cb))
  u_adp.register_adapter_hooks!(
    Ffi.fn_addr(u_t12.fill_d3d11_1_device_funcs!),
    Ffi.fn_addr(u_dxgi.fill_dxgi1_5_base_funcs!),
    Ffi.null
  )
  mut adp_obj = u_sm.Umd11Adapter.new(
    magic: u_sm.UMD11_ADAPTER_MAGIC, iface_version: u_ddi.D3DWDDM2_0_DDI_INTERFACE_VERSION,
    build_version: u_ddi.D3DWDDM2_0_DDI_BUILD_VERSION, flags: 0_u32,
    h_rt_adapter: Ffi.null, p_adapter_callbacks: Ffi.null,
    shm_total_size: 268435456_u64, next_context_id: 1_u32, active_devices: 0_u32
  )
  mut dev_mem = Array[UInt8].filled(Mem.size_of[u_sm.Umd11Device](), 0_u8)
  mut dev_funcs = u_ddi.D3d11_1DdiDeviceFuncs.new(slots: FixedArray.filled(Ffi.null))
  mut dxgi_funcs = u_ddi.Dxgi1_5DdiBaseFunctions.new(slots: FixedArray.filled(Ffi.null))
  dxgi_base = u_ddi.DxgiDdiBaseArgs.new(pDXGIBaseCallbacks: Ffi.null, pDXGIDDIBaseFunctions: Mem.addr_of(dxgi_funcs))
  mut cd = u_ddi.D3d10DdiArgCreateDeviceWdk.new(
    hRTDevice: Ffi.null, Interface: u_ddi.D3DWDDM2_0_DDI_INTERFACE_VERSION, Version: u_ddi.D3DWDDM2_0_DDI_BUILD_VERSION,
    pKTCallbacks: Ffi.null, pWddm2_0DeviceFuncs: Mem.addr_of(dev_funcs), hDrvDevice: dev_mem.as_ptr,
    DXGIBaseDDI: dxgi_base, hRTCoreLayer: Ffi.null, pUMCallbacks: Ffi.null,
    Flags: 0_u32, ppfnRetrieveSubObject: Ffi.null
  )
  assert(u_adp.umd11_create_device(Mem.addr_of(adp_obj), Mem.addr_of(cd)) == u_ddi.S_OK)
  h_dev = dev_mem.as_ptr

  # 1. Compile real SM4 interpolated-RGB VS (`vs_4_0`: o0 = v0 [SV_POSITION], o1 = v1 [COLOR])
  mut vs_code: FixedArray[UInt32, 26] = FixedArray.filled(0_u32)
  vs_code[0] = 0x0001_0040_u32 # vs_4_0
  vs_code[1] = 26_u32
  # dcl_input v0.xyzw (op=95, len=3)
  vs_code[2] = (3_u32 << 24_u32) | 95_u32; vs_code[3] = 0x0010_10F2_u32; vs_code[4] = 0_u32
  # dcl_input v1.xyzw (op=95, len=3)
  vs_code[5] = (3_u32 << 24_u32) | 95_u32; vs_code[6] = 0x0010_10F2_u32; vs_code[7] = 1_u32
  # dcl_output_siv o0.xyzw, position (op=103, len=4)
  vs_code[8] = (4_u32 << 24_u32) | 103_u32; vs_code[9] = 0x0010_20F2_u32; vs_code[10] = 0_u32; vs_code[11] = 1_u32
  # dcl_output o1.xyzw (op=101, len=3)
  vs_code[12] = (3_u32 << 24_u32) | 101_u32; vs_code[13] = 0x0010_20F2_u32; vs_code[14] = 1_u32
  # mov o0.xyzw, v0.xyzw (op=54, len=5)
  vs_code[15] = (5_u32 << 24_u32) | 54_u32; vs_code[16] = 0x0010_20F2_u32; vs_code[17] = 0_u32; vs_code[18] = 0x0010_1E46_u32; vs_code[19] = 0_u32
  # mov o1.xyzw, v1.xyzw (op=54, len=5)
  vs_code[20] = (5_u32 << 24_u32) | 54_u32; vs_code[21] = 0x0010_20F2_u32; vs_code[22] = 1_u32; vs_code[23] = 0x0010_1E46_u32; vs_code[24] = 1_u32
  # ret (op=62, len=1)
  vs_code[25] = (1_u32 << 24_u32) | 62_u32

  mut vs_in_sig: FixedArray[u_ddi.D3d10DdiArgSignatureEntry, 2] = FixedArray.filled(
    u_ddi.D3d10DdiArgSignatureEntry.new(SystemValue: 0_u32, Register: 0_u32, Mask: 0x0F_u8, _pad0: 0_u8, _pad1: 0_u8, _pad2: 0_u8)
  )
  vs_in_sig[1] = u_ddi.D3d10DdiArgSignatureEntry.new(SystemValue: 0_u32, Register: 1_u32, Mask: 0x0F_u8, _pad0: 0_u8, _pad1: 0_u8, _pad2: 0_u8)
  mut vs_out_sig: FixedArray[u_ddi.D3d10DdiArgSignatureEntry, 2] = FixedArray.filled(
    u_ddi.D3d10DdiArgSignatureEntry.new(SystemValue: 1_u32, Register: 0_u32, Mask: 0x0F_u8, _pad0: 0_u8, _pad1: 0_u8, _pad2: 0_u8)
  )
  vs_out_sig[1] = u_ddi.D3d10DdiArgSignatureEntry.new(SystemValue: 0_u32, Register: 1_u32, Mask: 0x0F_u8, _pad0: 0_u8, _pad1: 0_u8, _pad2: 0_u8)
  mut vs_sigs = u_ddi.D3d10DdiArgStageIoSignatures.new(
    pInputSignature: Mem.addr_of(vs_in_sig), NumInputSignatureEntries: 2_u32,
    pOutputSignature: Mem.addr_of(vs_out_sig), NumOutputSignatureEntries: 2_u32
  )
  mut vs_mem = Array[UInt8].filled(Mem.size_of[u_sm.Umd11Shader](), 0_u8)
  u_t0.ddi_create_vertex_shader(h_dev, Mem.addr_of(vs_code), vs_mem.as_ptr, Ffi.null, Mem.addr_of(vs_sigs))
  vs_spv_len = u_hcmd.read_u32_at(vs_mem.as_ptr, Mem.offset_of[u_sm.Umd11Shader, :spirv_len]())
  assert(vs_spv_len >= 120_u32 && (vs_spv_len % 4_u32) == 0_u32)

  # 2. Compile real SM4 interpolated-RGB PS (`ps_4_0`: o0 = v1 [linear COLOR])
  mut ps_code: FixedArray[UInt32, 14] = FixedArray.filled(0_u32)
  ps_code[0] = 0x0000_0040_u32 # ps_4_0
  ps_code[1] = 14_u32
  # dcl_input_ps linear v1.xyzw (op=98, interp=2<<11, len=3)
  ps_code[2] = (3_u32 << 24_u32) | (2_u32 << 11_u32) | 98_u32; ps_code[3] = 0x0010_10F2_u32; ps_code[4] = 1_u32
  # dcl_output o0.xyzw (op=101, len=3)
  ps_code[5] = (3_u32 << 24_u32) | 101_u32; ps_code[6] = 0x0010_20F2_u32; ps_code[7] = 0_u32
  # mov o0.xyzw, v1.xyzw (op=54, len=5)
  ps_code[8] = (5_u32 << 24_u32) | 54_u32; ps_code[9] = 0x0010_20F2_u32; ps_code[10] = 0_u32; ps_code[11] = 0x0010_1E46_u32; ps_code[12] = 1_u32
  # ret (op=62, len=1)
  ps_code[13] = (1_u32 << 24_u32) | 62_u32

  mut ps_in_sig: FixedArray[u_ddi.D3d10DdiArgSignatureEntry, 1] = FixedArray.filled(
    u_ddi.D3d10DdiArgSignatureEntry.new(SystemValue: 0_u32, Register: 1_u32, Mask: 0x0F_u8, _pad0: 0_u8, _pad1: 0_u8, _pad2: 0_u8)
  )
  mut ps_out_sig: FixedArray[u_ddi.D3d10DdiArgSignatureEntry, 1] = FixedArray.filled(
    u_ddi.D3d10DdiArgSignatureEntry.new(SystemValue: 64_u32, Register: 0_u32, Mask: 0x0F_u8, _pad0: 0_u8, _pad1: 0_u8, _pad2: 0_u8)
  )
  mut ps_sigs = u_ddi.D3d10DdiArgStageIoSignatures.new(
    pInputSignature: Mem.addr_of(ps_in_sig), NumInputSignatureEntries: 1_u32,
    pOutputSignature: Mem.addr_of(ps_out_sig), NumOutputSignatureEntries: 1_u32
  )
  mut ps_mem = Array[UInt8].filled(Mem.size_of[u_sm.Umd11Shader](), 0_u8)
  u_t0.ddi_create_pixel_shader(h_dev, Mem.addr_of(ps_code), ps_mem.as_ptr, Ffi.null, Mem.addr_of(ps_sigs))
  ps_spv_len = u_hcmd.read_u32_at(ps_mem.as_ptr, Mem.offset_of[u_sm.Umd11Shader, :spirv_len]())
  assert(ps_spv_len >= 120_u32 && (ps_spv_len % 4_u32) == 0_u32)
  # Offline (non-GPU-ready) or uncompiled shader MUST leave host_module_handle == 0 (never a fake local counter!)
  assert(u_hcmd.read_u64_at(ps_mem.as_ptr, Mem.offset_of[u_sm.Umd11Shader, :host_module_handle]()) == 0_u64)
  mut bad_ps_mem = Array[UInt8].filled(Mem.size_of[u_sm.Umd11Shader](), 0_u8)
  u_t0.ddi_create_pixel_shader(h_dev, Ffi.null, bad_ps_mem.as_ptr, Ffi.null, Ffi.null)
  assert(u_hcmd.read_u64_at(bad_ps_mem.as_ptr, Mem.offset_of[u_sm.Umd11Shader, :host_module_handle]()) == 0_u64)

  # 3. Create 2-element D3D10DDIARG_CREATEELEMENTLAYOUT (POSITION@0 + COLOR@16, 32B stride)
  mut ieds: FixedArray[u_ddi.D3d10DdiArgInputElementDesc, 2] = FixedArray.filled(
    u_ddi.D3d10DdiArgInputElementDesc.new(
      InputSlot: 0_u32, AlignedByteOffset: 0_u32, Format: u_fmts.DXGI_FORMAT_R32G32B32A32_FLOAT,
      InputSlotClass: 0_u32, InstanceDataStepRate: 0_u32, InputRegister: 0_u32
    )
  )
  ieds[1] = u_ddi.D3d10DdiArgInputElementDesc.new(
    InputSlot: 0_u32, AlignedByteOffset: 16_u32, Format: u_fmts.DXGI_FORMAT_R32G32B32A32_FLOAT,
    InputSlotClass: 0_u32, InstanceDataStepRate: 0_u32, InputRegister: 1_u32
  )
  mut il_arg = u_ddi.D3d10DdiArgCreateElementLayout.new(pVertexElements: Mem.addr_of(ieds), NumElements: 2_u32)
  mut il_mem = Array[UInt8].filled(Mem.size_of[u_sm.Umd11InputLayout](), 0_u8)
  u_t0.ddi_create_elem_layout(h_dev, Mem.addr_of(il_arg), il_mem.as_ptr, Ffi.null)
  assert(u_hcmd.read_u32_at(il_mem.as_ptr, Mem.offset_of[u_sm.Umd11InputLayout, :elem_count]()) == 2_u32)
  assert(u_hcmd.read_u32_at(il_mem.as_ptr, Mem.offset_of[u_sm.Umd11InputLayout, :stride_hint]()) == 32_u32)
  elems_base = Ffi.ptr_add(il_mem.as_ptr, Mem.offset_of[u_sm.Umd11InputLayout, :elems]())
  el1_ptr = Ffi.ptr_add(elems_base, Mem.size_of[u_sm.Umd11VertexElem]())
  assert(u_hcmd.read_u32_at(elems_base, Mem.offset_of[u_sm.Umd11VertexElem, :vk_format]()) == 109_u32)
  assert(u_hcmd.read_u32_at(el1_ptr, Mem.offset_of[u_sm.Umd11VertexElem, :vk_format]()) == 109_u32)
  assert(u_hcmd.read_u32_at(el1_ptr, Mem.offset_of[u_sm.Umd11VertexElem, :byte_offset]()) == 16_u32)
  assert(u_hcmd.read_u32_at(el1_ptr, Mem.offset_of[u_sm.Umd11VertexElem, :input_register]()) == 1_u32)

  # 4. Exercise Map/Unmap temporary bounce window (freed on Unmap -> 0 leaks, 0 shadow FB!)
  mut vb_mip = u_ddi.D3d10DdiMipInfo.new(TexelWidth: 96_u32, TexelHeight: 1_u32, TexelDepth: 1_u32, PhysicalWidth: 96_u32, PhysicalHeight: 1_u32, PhysicalDepth: 1_u32)
  mut vb_cr = u_ddi.D3d11DdiArgCreateResource.new(
    pMipInfoList: Mem.addr_of(vb_mip), pInitialDataUP: Ffi.null,
    ResourceDimension: u_ddi.D3D10DDIRESOURCE_BUFFER, Usage: u_ddi.D3D10_DDI_USAGE_DYNAMIC,
    BindFlags: u_ddi.D3D10_DDI_BIND_VERTEX_BUFFER, MapFlags: u_ddi.D3D10_DDI_MAP_WRITE, MiscFlags: 0_u32,
    Format: u_fmts.DXGI_FORMAT_UNKNOWN, SampleDesc: u_ddi.DxgiSampleDesc.new(Count: 1_u32, Quality: 0_u32),
    MipLevels: 1_u32, ArraySize: 1_u32, pPrimaryDesc: Ffi.null, ByteStride: 0_u32, DecoderBufferType: 0_u32, TextureLayout: 0_u32
  )
  mut vb_res = Array[UInt8].filled(Mem.size_of[u_sm.Umd11Resource](), 0_u8)
  u_t0.ddi_create_resource(h_dev, Mem.addr_of(vb_cr), vb_res.as_ptr, Ffi.null)
  mut vb_map = u_ddi.D3d10DdiMappedSubresource.new(pData: Ffi.null, RowPitch: 0_u32, DepthPitch: 0_u32)
  u_t0.ddi_resource_map(h_dev, vb_res.as_ptr, 0_u32, u_ddi.D3D10_DDI_MAP_WRITE_DISCARD, 0_u32, Mem.addr_of(vb_map))
  assert(!Ffi.null?(vb_map.pData))
  u_t0.ddi_resource_unmap(h_dev, vb_res.as_ptr, 0_u32)
  assert(Ffi.null?(u_hcmd.read_ptr_at(vb_res.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :map_cpu_ptr]())))

  u_t0.ddi_destroy_resource(h_dev, vb_res.as_ptr)
  u_t0.ddi_destroy_shader(h_dev, vs_mem.as_ptr)
  u_t0.ddi_destroy_shader(h_dev, ps_mem.as_ptr)
  u_t0.ddi_destroy_elem_layout(h_dev, il_mem.as_ptr)
  u_t0.ddi_destroy_device(h_dev)
  assert(u_adp.umd11_close_adapter(Mem.addr_of(adp_obj)) == u_ddi.S_OK)
end

# ============================================================================
# 4. Live KMD Escape + BAR4 SHM VkGpuClient Session End-to-End Test
# ============================================================================

trusted def push_mock_comp_pkt!(
  shm_ptr: RawPtr,
  q0_off: UInt64,
  comp_base: UInt64,
  mut comp_pos: UInt64,
  opcode: UInt16,
  seq_id: UInt64,
  payload_ptr: RawPtr,
  payload_len: UInt64
)
  padded = ((32_u64 + payload_len + 63_u64) / 64_u64) * 64_u64
  pkt = Ffi.ptr_add(shm_ptr, (comp_base + comp_pos).to_i64)
  u_hcmd.write_u32_at!(pkt, 0_u64, padded.to_u32)
  u_hcmd.write_u32_at!(pkt, 4_u64, opcode.to_u32 | (1_u32 << 16_u32))
  u_hcmd.write_u64_at!(pkt, 8_u64, seq_id)
  u_hcmd.write_u64_at!(pkt, 16_u64, 0_u64)
  u_hcmd.write_u32_at!(pkt, 24_u64, payload_len.to_u32)
  u_hcmd.write_u32_at!(pkt, 28_u64, 0_u32)
  if payload_len > 0_u64 && !Ffi.null?(payload_ptr)
    cc_heap.fs_copy_bytes!(Ffi.ptr_add(pkt, 32_u64), payload_ptr, payload_len)
  end
  comp_pos += padded
  u_hcmd.write_u64_at!(shm_ptr, q0_off + cc_tr.QPC_OFF_COMP_HEAD, comp_pos)
end

trusted def test_live_kmd_escape_and_shm_cmdring!
  shm_len: UInt64 = 524288_u64
  mut shm_buf = Array[UInt8].filled(shm_len, 0_u8)
  shm_ptr = shm_buf.as_ptr
  shm_addr = cc_heap.fs_ptr_to_u64(shm_ptr)

  # Populate valid Helios SHM Superblock + QueuePairControl[0]
  u_hcmd.write_u32_at!(shm_ptr, cc_tr.SB_OFF_MAGIC, cc_tr.HELIOS_SHM_MAGIC_U32)
  u_hcmd.write_u32_at!(shm_ptr, cc_tr.SB_OFF_QUEUE_COUNT, 4_u32)
  u_hcmd.write_u64_at!(shm_ptr, cc_tr.SB_OFF_STATUS_BLOCK_OFFSET, 0x1000_u64)
  u_hcmd.write_u64_at!(shm_ptr, cc_tr.SB_OFF_QUEUE_TABLE_OFFSET, 0x2000_u64)
  u_hcmd.write_u32_at!(shm_ptr, cc_tr.SB_OFF_MAX_INLINE_PACKET_BYTES, 4096_u32)
  u_hcmd.write_u64_at!(shm_ptr, cc_tr.SB_OFF_COHERENT_HEAP_OFFSET, 0x30000_u64)
  u_hcmd.write_u64_at!(shm_ptr, cc_tr.SB_OFF_COHERENT_HEAP_SIZE, 0x30000_u64)
  q0_off: UInt64 = 0x2000_u64
  u_hcmd.write_u64_at!(shm_ptr, q0_off + cc_tr.QPC_OFF_CMD_RING_OFFSET, 0x10000_u64)
  u_hcmd.write_u64_at!(shm_ptr, q0_off + cc_tr.QPC_OFF_CMD_RING_CAPACITY, 65536_u64)
  u_hcmd.write_u64_at!(shm_ptr, q0_off + cc_tr.QPC_OFF_COMP_RING_OFFSET, 0x20000_u64)
  u_hcmd.write_u64_at!(shm_ptr, q0_off + cc_tr.QPC_OFF_COMP_RING_CAPACITY, 65536_u64)

  # Pre-stage synchronous DXVK host replies in CompRing so VkGpuClient boots & tears down synchronously!
  mut comp_pos: UInt64 = 0_u64
  # seq 1: OP_CTRL_CREATE_CONTEXT (0x0004) -> inst_ctx_id = 7
  mut r_ctx: FixedArray[UInt64, 1] = FixedArray.filled(7_u64)
  push_mock_comp_pkt!(shm_ptr, q0_off, 0x20000_u64, mut comp_pos, cc_gw.OP_CTRL_CREATE_CONTEXT, 1_u64, Mem.addr_of(r_ctx), 8_u64)
  # seq 2: OP_VK_CREATE_DEVICE (0x0105) -> 18B CreateDeviceResp (VK_SUCCESS=0)
  mut r_dev: FixedArray[UInt8, 24] = FixedArray.filled(0_u8)
  push_mock_comp_pkt!(shm_ptr, q0_off, 0x20000_u64, mut comp_pos, cc_gw.OP_VK_CREATE_DEVICE, 2_u64, Mem.addr_of(r_dev), 18_u64)
  # seq 3..48: 24B zero-rc reply (`rc=0, size=256, align=16, mt_bits=3`) satisfies BOTH
  # 4B VK_SUCCESS RPCs AND 24B GetBufferMemReqs/GetImageMemReqs replies!
  mut r_ok: FixedArray[UInt8, 24] = FixedArray.filled(0_u8)
  r_ok_p = Mem.addr_of(r_ok)
  u_hcmd.write_u32_at!(r_ok_p, 0_u64, 0_u32)
  u_hcmd.write_u64_at!(r_ok_p, 4_u64, 256_u64)
  u_hcmd.write_u64_at!(r_ok_p, 12_u64, 16_u64)
  u_hcmd.write_u32_at!(r_ok_p, 20_u64, 3_u32)
  mut sq: UInt64 = 3_u64
  while sq <= 48_u64
    push_mock_comp_pkt!(shm_ptr, q0_off, 0x20000_u64, mut comp_pos, cc_gw.OP_VK_CREATE_PIPELINE_LAYOUT, sq, r_ok_p, 24_u64)
    sq += 1_u64
  end

  trusted(reason: "install synthetic BAR4 SHM buffer for live pfnEscapeCb test") do
    TEST_MOCK_SHM_BASE = shm_addr
    TEST_MOCK_SHM_LEN = shm_len
    TEST_ESC_MAP_CALLS = 0_u32
    TEST_ESC_UNMAP_CALLS = 0_u32
    TEST_ESC_LEASE_CALLS = 0_u32
    TEST_ESC_RELEASE_CALLS = 0_u32
  end

  u_adp.register_adapter_hooks!(
    Ffi.fn_addr(u_t12.fill_d3d11_1_device_funcs!),
    Ffi.fn_addr(u_dxgi.fill_dxgi1_5_base_funcs!),
    Ffi.null
  )
  mut adp_obj = u_sm.Umd11Adapter.new(
    magic: u_sm.UMD11_ADAPTER_MAGIC, iface_version: u_ddi.D3D11_1_DDI_INTERFACE_VERSION,
    build_version: u_ddi.D3D11_1_DDI_BUILD_VERSION, flags: 0_u32,
    h_rt_adapter: Ffi.null, p_adapter_callbacks: Ffi.null,
    shm_total_size: shm_len, next_context_id: 1_u32, active_devices: 0_u32
  )
  mut kt_tbl: FixedArray[RawPtr, 48] = FixedArray.filled(Ffi.null)
  kt_tbl[u_hcmd.KTCB_ESCAPE.to_u64] = Ffi.fn_addr(test_mock_kmd_escape_cb)

  mut dev_mem = Array[UInt8].filled(Mem.size_of[u_sm.Umd11Device](), 0_u8)
  mut dev_funcs = u_ddi.D3d11_1DdiDeviceFuncs.new(slots: FixedArray.filled(Ffi.null))
  mut dxgi_funcs = u_ddi.Dxgi1_5DdiBaseFunctions.new(slots: FixedArray.filled(Ffi.null))
  dxgi_base = u_ddi.DxgiDdiBaseArgs.new(pDXGIBaseCallbacks: Ffi.null, pDXGIDDIBaseFunctions: Mem.addr_of(dxgi_funcs))
  mut cd = u_ddi.D3d10DdiArgCreateDeviceWdk.new(
    hRTDevice: Ffi.null, Interface: u_ddi.D3DWDDM2_0_DDI_INTERFACE_VERSION, Version: u_ddi.D3DWDDM2_0_DDI_BUILD_VERSION,
    pKTCallbacks: Mem.addr_of(kt_tbl), pWddm2_0DeviceFuncs: Mem.addr_of(dev_funcs), hDrvDevice: dev_mem.as_ptr,
    DXGIBaseDDI: dxgi_base, hRTCoreLayer: Ffi.null, pUMCallbacks: Ffi.null,
    Flags: 0_u32, ppfnRetrieveSubObject: Ffi.null
  )
  assert(u_adp.umd11_create_device(Mem.addr_of(adp_obj), Mem.addr_of(cd)) == u_ddi.S_OK)
  h_dev = dev_mem.as_ptr
  assert(u_hcmd.read_u32_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :shm_attached]()) == 1_u32)
  assert(u_hcmd.read_u32_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :gpu_ready]()) == 1_u32)
  assert(trusted(reason: "verify ESC_LEASE_SHM_QUEUE invoked") do TEST_ESC_LEASE_CALLS end == 1_u32)
  assert(trusted(reason: "verify ESC_MAP_SHM_USER invoked") do TEST_ESC_MAP_CALLS end == 1_u32)

  # Verify CmdRing received real OP_CTRL_CREATE_CONTEXT (0x0004) + OP_VK_CREATE_DEVICE (0x0105) +
  # OP_VK_CREATE_DESC_SET_LAYOUT (46 bindings) + OP_VK_CREATE_PIPELINE_LAYOUT (2 sets) + OP_VK_CREATE_FENCE!
  cmd_head = u_hcmd.read_u64_at(shm_ptr, q0_off + cc_tr.QPC_OFF_CMD_HEAD)
  assert(cmd_head >= 6000_u64)
  pkt0_op = (u_hcmd.read_u32_at(shm_ptr, 0x10000_u64 + 4_u64) & 0xFFFF_u32).to_u16
  assert(pkt0_op == cc_gw.OP_CTRL_CREATE_CONTEXT)
  pkt0_sz = u_hcmd.read_u32_at(shm_ptr, 0x10000_u64).to_u64
  pkt1_op = (u_hcmd.read_u32_at(shm_ptr, 0x10000_u64 + pkt0_sz + 4_u64) & 0xFFFF_u32).to_u16
  assert(pkt1_op == cc_gw.OP_VK_CREATE_DEVICE)
  pkt1_sz = u_hcmd.read_u32_at(shm_ptr, 0x10000_u64 + pkt0_sz).to_u64
  pkt2_op = (u_hcmd.read_u32_at(shm_ptr, 0x10000_u64 + pkt0_sz + pkt1_sz + 4_u64) & 0xFFFF_u32).to_u16
  assert(pkt2_op == cc_gw.OP_VK_CREATE_DESC_SET_LAYOUT)
  pkt2_sz = u_hcmd.read_u32_at(shm_ptr, 0x10000_u64 + pkt0_sz + pkt1_sz).to_u64
  pkt3_op = (u_hcmd.read_u32_at(shm_ptr, 0x10000_u64 + pkt0_sz + pkt1_sz + pkt2_sz + 4_u64) & 0xFFFF_u32).to_u16
  assert(pkt3_op == cc_gw.OP_VK_CREATE_PIPELINE_LAYOUT)
  pkt3_sz = u_hcmd.read_u32_at(shm_ptr, 0x10000_u64 + pkt0_sz + pkt1_sz + pkt2_sz).to_u64
  pkt4_op = (u_hcmd.read_u32_at(shm_ptr, 0x10000_u64 + pkt0_sz + pkt1_sz + pkt2_sz + pkt3_sz + 4_u64) & 0xFFFF_u32).to_u16
  assert(pkt4_op == cc_gw.OP_VK_CREATE_FENCE)

  # Verify Set 0 (PS) + Set 1 (VS) descriptor sets & dummy fallback resources are initialized!
  assert(u_hcmd.read_u64_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :vk_dsl_stage]()) != 0_u64)
  assert(u_hcmd.read_u64_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :vk_pipe_layout]()) != 0_u64)
  assert(u_hcmd.read_u64_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :vk_desc_pool]()) != 0_u64)
  assert(u_hcmd.read_u64_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :vk_ds_ps]()) != 0_u64)
  assert(u_hcmd.read_u64_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :vk_ds_vs]()) != 0_u64)
  assert(u_hcmd.read_u64_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :vk_dummy_ubo_buf]()) != 0_u64)
  assert(u_hcmd.read_u64_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :vk_dummy_iv]()) != 0_u64)
  assert(u_hcmd.read_u64_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :vk_dummy_sampler]()) != 0_u64)
  assert(u_sm.stage_desc_binding_type(0_u32) == u_sm.VK_DESC_TYPE_UNIFORM_BUFFER)
  assert(u_sm.stage_desc_binding_type(13_u32) == u_sm.VK_DESC_TYPE_UNIFORM_BUFFER)
  assert(u_sm.stage_desc_binding_type(14_u32) == u_sm.VK_DESC_TYPE_SAMPLER)
  assert(u_sm.stage_desc_binding_type(29_u32) == u_sm.VK_DESC_TYPE_SAMPLER)
  assert(u_sm.stage_desc_binding_type(30_u32) == u_sm.VK_DESC_TYPE_SAMPLED_IMAGE)
  assert(u_sm.stage_desc_binding_type(45_u32) == u_sm.VK_DESC_TYPE_SAMPLED_IMAGE)
  assert(u_sm.clamp_ubo_bind_range(1024_u64, 256_u64, 256_u64) == 256_u64)
  assert(u_sm.clamp_ubo_bind_range(131072_u64, 0_u64, 0_u64) == 65536_u64)

  # Verify per-device atomic rpc_lock is shared across shm_tr and gpu_cli.tr and cleanly unlocked (`#859`/`#863`)
  exp_lock_addr = u_sm.device_rpc_lock_addr(h_dev)
  assert(exp_lock_addr != 0_u64)
  tr_lock_addr = u_hcmd.read_u64_at(
    Ffi.ptr_add(h_dev, Mem.offset_of[u_sm.Umd11Device, :shm_tr]()),
    Mem.offset_of[cc_tr.WinShmTransport, :rpc_lock_addr]()
  )
  assert(tr_lock_addr == exp_lock_addr)
  cli_live = u_sm.device_load_gpu_cli(h_dev)
  assert(cli_live.tr.rpc_lock_addr == exp_lock_addr)
  assert(u_hcmd.read_u32_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :rpc_lock]()) == 0_u32)
  assert(u_hcmd.read_u32_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :hcmd_lock]()) == 0_u32)

  # DestroyDevice must cleanly destroy Vulkan session, free HCMD buffer, and invoke ESC_UNMAP + ESC_RELEASE!
  u_t0.ddi_destroy_device(h_dev)
  assert(u_hcmd.read_u32_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :gpu_ready]()) == 0_u32)
  assert(u_hcmd.read_u32_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :rpc_lock]()) == 0_u32)
  assert(u_hcmd.read_u32_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :hcmd_lock]()) == 0_u32)
  assert(u_hcmd.read_u64_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :vk_ds_ps]()) == 0_u64)
  assert(u_hcmd.read_u64_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :vk_ds_vs]()) == 0_u64)
  assert(u_hcmd.read_u32_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :shm_attached]()) == 0_u32)
  assert(trusted(reason: "verify ESC_UNMAP_SHM_USER invoked") do TEST_ESC_UNMAP_CALLS end == 1_u32)
  assert(trusted(reason: "verify ESC_RELEASE_SHM_QUEUE invoked") do TEST_ESC_RELEASE_CALLS end == 1_u32)
end

# ============================================================================
# 5. Deterministic 500-Iteration PRNG Fuzzer (Zero Panics / Zero Leaks)
# ============================================================================

def test_prng_fuzzer!
  mut seed: UInt64 = 0x9E37_79B9_7F4A_7C15_u64
  mut dr = u_ring.DynamicStagingRing.create(0x0010_0000_u64, 65536_u64)
  mut fence: UInt64 = 1_u64
  mut i: UInt32 = 0_u32
  while i < 500_u32
    seed = seed * 6364136223846793005_u64 + 1442695040888963407_u64
    fmt = ((seed >> 16_u64) % 130_u64).to_u32
    _ = u_fmts.dxgi_format_to_vk(fmt)
    _ = u_fmts.check_format_support_flags(fmt)
    sz = ((seed >> 24_u64) % 4096_u64) + 16_u64
    al = dr.alloc_discard!(sz, 256_u64)
    if al.ok == 0_u32
      _ = dr.reclaim_completed!(fence)
    elsif (i % 8_u32) == 0_u32
      _ = dr.seal_epoch!(fence)
      fence += 1_u64
    end
    i += 1_u32
  end
  assert(dr.total_discards > 0_u64)
end

# ============================================================================
# 6. WDDM 2.x pfnAllocateCb / pfnDeallocateCb / OpenResource / pfnPresentCb Test
# ============================================================================

trusted def test_wddm_kmd_alloc_open_context_and_dxgi_present_cb!
  # Verify exact x64/x86 WDK struct sizes matching live Win11 26100 d3d10warp.dll!
  if Mem.size_of[RawPtr]() == 8_u64
    assert(Mem.size_of[u_ddi.D3dDdiAllocationInfo]() == 40_u64)
    assert(Mem.size_of[u_ddi.D3dDdiCbAllocate]() == 40_u64)
    assert(Mem.size_of[u_ddi.D3dDdiCbDeallocate]() == 24_u64)
    assert(Mem.size_of[u_ddi.D3dDdiOpenAllocationInfo]() == 24_u64)
    assert(Mem.size_of[u_ddi.D3d10DdiArgOpenResource]() == 40_u64)
    assert(Mem.size_of[u_ddi.D3dDdiCbCreateContextVirtual]() == 40_u64)
    assert(Mem.size_of[u_ddi.D3dDdiCbCreateContext]() == 96_u64)
    assert(Mem.size_of[u_ddi.DxgiDdiCbPresent]() == 592_u64)
  end

  trusted(reason: "reset mock WDDM callback counters") do
    TEST_ALLOC_CALLS = 0_u32
    TEST_ALLOC_LAST_FLAGS = 0_u32
    TEST_ALLOC_LAST_PRIV_MAGIC = 0_u32
    TEST_ALLOC_LAST_HRES = 0_u64
    TEST_DEALLOC_CALLS = 0_u32
    TEST_CREATE_CTX_VIRT_CALLS = 0_u32
    TEST_DESTROY_CTX_CALLS = 0_u32
    TEST_DXGI_PRESENT_CB_CALLS = 0_u32
    TEST_DXGI_PRESENT_LAST_SRC = 0_u32
    TEST_DXGI_PRESENT_LAST_CTX = 0_u64
    TEST_DXGI_PRESENT_LAST_KMD_CTX = 0_u64
    TEST_DXGI_PRESENT_LAST_PRIV_MAGIC = 0_u32
    TEST_SET_DISPLAY_MODE_CALLS = 0_u32
    TEST_SET_DISPLAY_MODE_LAST_PRIM = 0_u32
    TEST_SET_DISPLAY_MODE_RET_HR = u_ddi.S_OK
  end

  u_adp.register_adapter_hooks!(
    Ffi.fn_addr(u_t12.fill_d3d11_1_device_funcs!),
    Ffi.fn_addr(u_dxgi.fill_dxgi1_5_base_funcs!),
    Ffi.null
  )
  mut adp_obj = u_sm.Umd11Adapter.new(
    magic: u_sm.UMD11_ADAPTER_MAGIC, iface_version: u_ddi.D3DWDDM2_0_DDI_INTERFACE_VERSION,
    build_version: u_ddi.D3DWDDM2_0_DDI_BUILD_VERSION, flags: 0_u32,
    h_rt_adapter: Ffi.null, p_adapter_callbacks: Ffi.null,
    shm_total_size: 268435456_u64, next_context_id: 1_u32, active_devices: 0_u32
  )
  mut kt_tbl: FixedArray[RawPtr, 48] = FixedArray.filled(Ffi.null)
  kt_tbl[u_hcmd.KTCB_ALLOCATE.to_u64] = Ffi.fn_addr(test_mock_kmd_allocate_cb)
  kt_tbl[u_hcmd.KTCB_DEALLOCATE.to_u64] = Ffi.fn_addr(test_mock_kmd_deallocate_cb)
  kt_tbl[u_hcmd.KTCB_SET_DISPLAY_MODE.to_u64] = Ffi.fn_addr(test_mock_kmd_set_display_mode_cb)
  kt_tbl[u_hcmd.KTCB_CREATE_CONTEXT_VIRTUAL.to_u64] = Ffi.fn_addr(test_mock_kmd_create_ctx_virt_cb)
  kt_tbl[u_hcmd.KTCB_DESTROY_CONTEXT.to_u64] = Ffi.fn_addr(test_mock_kmd_destroy_ctx_cb)
  mut dxgi_cb_tbl: FixedArray[RawPtr, 4] = FixedArray.filled(Ffi.null)
  dxgi_cb_tbl[u_ddi.DXGICB_PRESENT.to_u64] = Ffi.fn_addr(test_mock_dxgi_present_cb)

  mut dev_mem = Array[UInt8].filled(Mem.size_of[u_sm.Umd11Device](), 0_u8)
  mut dev_funcs = u_ddi.D3d11_1DdiDeviceFuncs.new(slots: FixedArray.filled(Ffi.null))
  mut dxgi_funcs = u_ddi.Dxgi1_5DdiBaseFunctions.new(slots: FixedArray.filled(Ffi.null))
  dxgi_base = u_ddi.DxgiDdiBaseArgs.new(
    pDXGIBaseCallbacks: Mem.addr_of(dxgi_cb_tbl),
    pDXGIDDIBaseFunctions: Mem.addr_of(dxgi_funcs)
  )
  fake_rt_dev = cc_heap.fs_u64_to_ptr(0x0000_0000_D110_0001_u64)
  mut cd = u_ddi.D3d10DdiArgCreateDeviceWdk.new(
    hRTDevice: fake_rt_dev, Interface: u_ddi.D3DWDDM2_0_DDI_INTERFACE_VERSION, Version: u_ddi.D3DWDDM2_0_DDI_BUILD_VERSION,
    pKTCallbacks: Mem.addr_of(kt_tbl), pWddm2_0DeviceFuncs: Mem.addr_of(dev_funcs), hDrvDevice: dev_mem.as_ptr,
    DXGIBaseDDI: dxgi_base, hRTCoreLayer: Ffi.null, pUMCallbacks: Ffi.null,
    Flags: 0_u32, ppfnRetrieveSubObject: Ffi.null
  )
  assert(u_adp.umd11_create_device(Mem.addr_of(adp_obj), Mem.addr_of(cd)) == u_ddi.S_OK)
  h_dev = dev_mem.as_ptr
  assert(trusted(reason: "verify CreateContextVirtualCb invoked") do TEST_CREATE_CTX_VIRT_CALLS end == 1_u32)
  assert(!Ffi.null?(u_hcmd.read_ptr_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :h_kmd_context]())))

  # 1. Create Primary swapchain texture -> must invoke pfnAllocateCb with Primary=1 + 'HLPD' + hRTResource
  mut mip0 = u_ddi.D3d10DdiMipInfo.new(TexelWidth: 1920_u32, TexelHeight: 1080_u32, TexelDepth: 1_u32, PhysicalWidth: 1920_u32, PhysicalHeight: 1080_u32, PhysicalDepth: 1_u32)
  mut prim_desc = u_ddi.DxgiDdiPrimaryDesc.new(Flags: 0_u32, VidPnSourceId: 0_u32)
  mut cr_prim = u_ddi.D3d11DdiArgCreateResource.new(
    pMipInfoList: Mem.addr_of(mip0), pInitialDataUP: Ffi.null,
    ResourceDimension: u_ddi.D3D10DDIRESOURCE_TEXTURE2D, Usage: u_ddi.D3D10_DDI_USAGE_DEFAULT,
    BindFlags: u_ddi.D3D10_DDI_BIND_RENDER_TARGET | u_ddi.D3D10_DDI_BIND_PRESENT,
    MapFlags: 0_u32, MiscFlags: 0_u32,
    Format: u_fmts.DXGI_FORMAT_B8G8R8A8_UNORM, SampleDesc: u_ddi.DxgiSampleDesc.new(Count: 1_u32, Quality: 0_u32),
    MipLevels: 1_u32, ArraySize: 1_u32, pPrimaryDesc: Mem.addr_of(prim_desc),
    ByteStride: 0_u32, DecoderBufferType: 0_u32, TextureLayout: 0_u32
  )
  mut res_prim = Array[UInt8].filled(Mem.size_of[u_sm.Umd11Resource](), 0_u8)
  fake_rt_res1 = cc_heap.fs_u64_to_ptr(0x0000_0000_BEEF_0001_u64)
  u_t0.ddi_create_resource(h_dev, Mem.addr_of(cr_prim), res_prim.as_ptr, fake_rt_res1)
  assert(trusted(reason: "verify pfnAllocateCb called for primary") do TEST_ALLOC_CALLS end == 1_u32)
  assert(trusted(reason: "verify Primary flag set") do TEST_ALLOC_LAST_FLAGS end == u_ddi.D3DDDI_ALLOCATIONINFO_FLAG_PRIMARY)
  assert(trusted(reason: "verify HLPD magic passed to KMD") do TEST_ALLOC_LAST_PRIV_MAGIC end == u_ddi.HELIOS_UMD_PRIVATE_DATA_MAGIC)
  assert(trusted(reason: "verify hRTResource passed to pfnAllocateCb") do TEST_ALLOC_LAST_HRES end == 0x0000_0000_BEEF_0001_u64)
  assert(u_hcmd.read_u32_at(res_prim.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :d3dkmt_alloc_handle]()) == 0x4000_0001_u32)
  assert(u_hcmd.read_u32_at(res_prim.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :has_kmd_alloc]()) == 1_u32)

  # 2. Create Shared NT-Handle texture (Brave ANGLE/Skia/Viz) -> must invoke pfnAllocateCb with Primary=0
  mut cr_sh = u_ddi.D3d11DdiArgCreateResource.new(
    pMipInfoList: Mem.addr_of(mip0), pInitialDataUP: Ffi.null,
    ResourceDimension: u_ddi.D3D10DDIRESOURCE_TEXTURE2D, Usage: u_ddi.D3D10_DDI_USAGE_DEFAULT,
    BindFlags: u_ddi.D3D10_DDI_BIND_SHADER_RESOURCE,
    MapFlags: 0_u32, MiscFlags: u_ddi.D3D11_DDI_RESOURCE_MISC_SHARED_NTHANDLE | u_ddi.D3D10_DDI_RESOURCE_MISC_SHARED_KEYEDMUTEX,
    Format: u_fmts.DXGI_FORMAT_B8G8R8A8_UNORM, SampleDesc: u_ddi.DxgiSampleDesc.new(Count: 1_u32, Quality: 0_u32),
    MipLevels: 1_u32, ArraySize: 1_u32, pPrimaryDesc: Ffi.null,
    ByteStride: 0_u32, DecoderBufferType: 0_u32, TextureLayout: 0_u32
  )
  mut res_sh = Array[UInt8].filled(Mem.size_of[u_sm.Umd11Resource](), 0_u8)
  fake_rt_res2 = cc_heap.fs_u64_to_ptr(0x0000_0000_BEEF_0002_u64)
  u_t0.ddi_create_resource(h_dev, Mem.addr_of(cr_sh), res_sh.as_ptr, fake_rt_res2)
  assert(trusted(reason: "verify pfnAllocateCb called for shared texture") do TEST_ALLOC_CALLS end == 2_u32)
  assert(trusted(reason: "verify Primary flag 0 for non-primary shared") do TEST_ALLOC_LAST_FLAGS end == 0_u32)
  assert(u_hcmd.read_u32_at(res_sh.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :d3dkmt_alloc_handle]()) == 0x4000_0002_u32)

  # 3. OpenResource via exact WDK D3D10DDIARG_OPENRESOURCE -> parses pOpenAllocationInfo[0].pPrivateDriverData
  mut shared_priv = u_hcmd.build_umd_private_data(
    0xCAFE_1234_u64, 1280_u32, 720_u32, 1_u32, 1_u32,
    u_fmts.DXGI_FORMAT_B8G8R8A8_UNORM, 5120_u32, 1_u32,
    u_ddi.HLPD_FLAG_SHARED | u_ddi.HLPD_FLAG_NT_HANDLE, 0_u32, 3686400_u64
  )
  mut open_ai = u_ddi.D3dDdiOpenAllocationInfo.new(
    hAllocation: 0x4000_0099_u32,
    pPrivateDriverData: Mem.addr_of(shared_priv),
    PrivateDriverDataSize: Mem.size_of[u_ddi.HeliosUmdPrivateDriverData]().to_u32
  )
  mut open_arg = u_ddi.D3d10DdiArgOpenResource.new(
    NumAllocations: 1_u32,
    pOpenAllocationInfo: Mem.addr_of(open_ai),
    hKMResource: 0x8000_0099_u32,
    pPrivateDriverData: Ffi.null,
    PrivateDriverDataSize: 0_u32
  )
  mut res_open = Array[UInt8].filled(Mem.size_of[u_sm.Umd11Resource](), 0_u8)
  fake_rt_res3 = cc_heap.fs_u64_to_ptr(0x0000_0000_BEEF_0003_u64)
  u_t0.ddi_open_resource(h_dev, Mem.addr_of(open_arg), res_open.as_ptr, fake_rt_res3)
  assert(u_hcmd.read_u64_at(res_open.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :global_surf_id]()) == 0xCAFE_1234_u64)
  assert(u_hcmd.read_u32_at(res_open.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :width]()) == 1280_u32)
  assert(u_hcmd.read_u32_at(res_open.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :height]()) == 720_u32)
  assert(u_hcmd.read_u32_at(res_open.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :d3dkmt_alloc_handle]()) == 0x4000_0099_u32)
  assert(u_hcmd.read_u32_at(res_open.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :has_kmd_alloc]()) == 1_u32)

  # 3b. OpenResource with global_surf_id == 0 (DWM SharedPrimarySurface fallback!) -> MUST query ESC_ALLOC_GET_GLOBAL_ID!
  kt_tbl[u_hcmd.KTCB_ESCAPE.to_u64] = Ffi.fn_addr(test_mock_kmd_escape_cb)
  mut zero_priv = u_hcmd.build_umd_private_data(
    0_u64, 1920_u32, 1080_u32, 1_u32, 1_u32,
    u_fmts.DXGI_FORMAT_B8G8R8A8_UNORM, 7680_u32, 1_u32,
    u_ddi.HLPD_FLAG_PRIMARY | u_ddi.HLPD_FLAG_SHARED, 0_u32, 8294400_u64
  )
  mut open_ai_zero = u_ddi.D3dDdiOpenAllocationInfo.new(
    hAllocation: 0x4000_00AA_u32,
    pPrivateDriverData: Mem.addr_of(zero_priv),
    PrivateDriverDataSize: Mem.size_of[u_ddi.HeliosUmdPrivateDriverData]().to_u32
  )
  mut open_arg_zero = u_ddi.D3d10DdiArgOpenResource.new(
    NumAllocations: 1_u32, pOpenAllocationInfo: Mem.addr_of(open_ai_zero),
    hKMResource: 0x8000_00AA_u32, pPrivateDriverData: Ffi.null, PrivateDriverDataSize: 0_u32
  )
  mut res_open_zero = Array[UInt8].filled(Mem.size_of[u_sm.Umd11Resource](), 0_u8)
  u_t0.ddi_open_resource(h_dev, Mem.addr_of(open_arg_zero), res_open_zero.as_ptr, Ffi.null)
  assert(u_hcmd.read_u64_at(res_open_zero.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :global_surf_id]()) == 0xCAFE_5555_u64)
  kt_tbl[u_hcmd.KTCB_ESCAPE.to_u64] = Ffi.null
  u_t0.ddi_destroy_resource(h_dev, res_open_zero.as_ptr)
  trusted(reason: "restore dealloc counter after res_open_zero test") do TEST_DEALLOC_CALLS -= 1_u32 end

  # 4. DXGI Present1 -> MUST invoke pDXGIBaseCallbacks->pfnPresentCb(hRTDevice, &DXGIDDICB_PRESENT)!
  mut pres_surfs: FixedArray[RawPtr, 1] = FixedArray.filled(res_prim.as_ptr)
  fake_dxgi_ctx = cc_heap.fs_u64_to_ptr(0x0000_0000_D861_0007_u64)
  mut p1 = u_ddi.DxgiDdiArgPresent1.new(
    hDevice: h_dev, phSurfacesToPresent: Mem.addr_of(pres_surfs), SurfacesToPresent: 1_u32,
    hDstResource: Ffi.null, DstSubResourceIndex: 0_u32, pDXGIContext: fake_dxgi_ctx,
    Flags: 2_u32, FlipInterval: 1_u32, Reserved: 0_u32, pDirtyRects: Ffi.null, DirtyRects: 0_u32, BackBufferMultiplicity: 0_u32
  )
  assert(u_dxgi.dxgi_present1(Mem.addr_of(p1)) == u_ddi.S_OK)
  assert(trusted(reason: "verify pfnPresentCb invoked") do TEST_DXGI_PRESENT_CB_CALLS end == 1_u32)
  assert(trusted(reason: "verify hSrcAllocation forwarded") do TEST_DXGI_PRESENT_LAST_SRC end == 0x4000_0001_u32)
  assert(trusted(reason: "verify pDXGIContext copied verbatim") do TEST_DXGI_PRESENT_LAST_CTX end == 0x0000_0000_D861_0007_u64)
  assert(trusted(reason: "verify KMD hContext forwarded") do TEST_DXGI_PRESENT_LAST_KMD_CTX end == 0xC07E_0001_u64)
  assert(trusted(reason: "verify 48B HLDT private data passed") do TEST_DXGI_PRESENT_LAST_PRIV_MAGIC end == u_ddi.HELIOS_DMA_PRIVATE_DATA_MAGIC)

  # 4b. DXGI SetDisplayMode -> MUST invoke pKTCallbacks->pfnSetDisplayModeCb (slot 4) with hPrimaryAllocation!
  mut sdm_arg = u_dxgi.DxgiDdiArgSetDisplayMode.new(hDevice: h_dev, hResource: res_prim.as_ptr, SubResourceIndex: 0_u32)
  assert(u_dxgi.dxgi_set_display_mode(Mem.addr_of(sdm_arg)) == u_ddi.S_OK)
  assert(trusted(reason: "verify pfnSetDisplayModeCb called") do TEST_SET_DISPLAY_MODE_CALLS end == 1_u32)
  assert(trusted(reason: "verify primary D3DKMT_HANDLE forwarded to SetDisplayModeCb") do TEST_SET_DISPLAY_MODE_LAST_PRIM end == 0x4000_0001_u32)
  trusted(reason: "inject HRESULT error from mock SetDisplayModeCb") do TEST_SET_DISPLAY_MODE_RET_HR = -2147024809_i32 end
  assert(u_dxgi.dxgi_set_display_mode(Mem.addr_of(sdm_arg)) == -2147024809_i32)
  trusted(reason: "restore mock SetDisplayModeCb HRESULT") do TEST_SET_DISPLAY_MODE_RET_HR = u_ddi.S_OK end

  # 4c. DXGI GetMultiPlaneOverlayCaps -> MUST report 0 planes (consistent with KMD SupportMultiPlaneOverlay=FALSE)
  mut mpo_buf = Array[UInt8].filled(64_u64, 0xFF_u8)
  assert(u_dxgi.dxgi_get_mpo_caps(mpo_buf.as_ptr) == u_ddi.S_OK)
  assert(u_hcmd.read_u32_at(mpo_buf.as_ptr, Mem.size_of[RawPtr]() + 4_u64) == 0_u32)

  # 4d. DXGI Blt / Blt1 handles valid dst rects, zero fallback rects, and rejects null args
  mut blt_arg = u_dxgi.DxgiDdiArgBlt.new(
    hDevice: h_dev, hDstResource: res_prim.as_ptr, DstSubresource: 0_u32,
    DstLeft: 0_u32, DstTop: 0_u32, DstRight: 1920_u32, DstBottom: 1080_u32,
    hSrcResource: res_sh.as_ptr, SrcSubresource: 0_u32, Flags: 0_u32, Rotate: 1_u32
  )
  assert(u_dxgi.dxgi_blt(Mem.addr_of(blt_arg)) == u_ddi.S_OK)
  assert(u_dxgi.dxgi_blt1(Mem.addr_of(blt_arg)) == u_ddi.S_OK)
  assert(u_dxgi.dxgi_blt(Ffi.null) == u_ddi.E_INVALIDARG)

  # 4e. Swapchain RotateResourceIdentities + stale Umd11View.bound_vk_img_h detection!
  u_hcmd.write_u64_at!(res_prim.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :vk_img_h](), 0x1111_0001_u64)
  u_hcmd.write_u64_at!(res_sh.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :vk_img_h](), 0x2222_0002_u64)
  mut rtv_desc_rot = Array[UInt8].filled(32_u64, 0_u8)
  u_hcmd.write_vtable_slot!(rtv_desc_rot.as_ptr, 0_u32, res_prim.as_ptr)
  u_hcmd.write_u32_at!(rtv_desc_rot.as_ptr, Mem.size_of[RawPtr](), u_fmts.DXGI_FORMAT_B8G8R8A8_UNORM)
  mut rtv_rot = Array[UInt8].filled(Mem.size_of[u_sm.Umd11View](), 0_u8)
  u_t0.ddi_create_rtv(h_dev, rtv_desc_rot.as_ptr, rtv_rot.as_ptr, Ffi.null)
  u_hcmd.write_u64_at!(rtv_rot.as_ptr, Mem.offset_of[u_sm.Umd11View, :host_view_handle](), 0x9999_0001_u64)
  u_hcmd.write_u64_at!(rtv_rot.as_ptr, Mem.offset_of[u_sm.Umd11View, :bound_vk_img_h](), 0x1111_0001_u64)
  mut rot_arr: FixedArray[RawPtr, 2] = FixedArray.filled(Ffi.null)
  rot_arr[0] = res_prim.as_ptr
  rot_arr[1] = res_sh.as_ptr
  mut rot_arg = u_dxgi.DxgiDdiArgRotateResourceIdentities.new(hDevice: h_dev, pResources: Mem.addr_of(rot_arr), Resources: 2_u32)
  assert(u_dxgi.dxgi_rotate_resource_identities(Mem.addr_of(rot_arg)) == u_ddi.S_OK)
  assert(u_hcmd.read_u64_at(res_prim.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :vk_img_h]()) == 0x2222_0002_u64)
  assert(u_hcmd.read_u64_at(res_sh.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :vk_img_h]()) == 0x1111_0001_u64)
  # bound_vk_img_h (0x1111_0001) != rotated res_prim.vk_img_h (0x2222_0002) -> ensures live GPU path recreates VkImageView!
  assert(u_hcmd.read_u64_at(rtv_rot.as_ptr, Mem.offset_of[u_sm.Umd11View, :bound_vk_img_h]()) != u_hcmd.read_u64_at(res_prim.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :vk_img_h]()))
  u_t0.ddi_destroy_view(h_dev, rtv_rot.as_ptr)

  # 4f. Premultiplied alpha D3D11_1_DDI_BLEND_DESC parsing (DWM SrcBlend=ONE(2), DestBlend=INV_SRC_ALPHA(6))!
  mut bs_desc = Array[UInt8].filled(64_u64, 0_u8)
  u_hcmd.write_u32_at!(bs_desc.as_ptr, 8_u64, 1_u32)   # BlendEnable = TRUE
  u_hcmd.write_u32_at!(bs_desc.as_ptr, 16_u64, 2_u32)  # SrcBlend = D3D10_DDI_BLEND_ONE -> VK_BLEND_FACTOR_ONE (1)
  u_hcmd.write_u32_at!(bs_desc.as_ptr, 20_u64, 6_u32)  # DestBlend = D3D10_DDI_BLEND_INV_SRC_ALPHA -> 7
  u_hcmd.write_u32_at!(bs_desc.as_ptr, 24_u64, 1_u32)  # BlendOp = ADD -> 0
  u_hcmd.write_u32_at!(bs_desc.as_ptr, 28_u64, 2_u32)  # SrcBlendAlpha = ONE -> 1
  u_hcmd.write_u32_at!(bs_desc.as_ptr, 32_u64, 6_u32)  # DestBlendAlpha = INV_SRC_ALPHA -> 7
  u_hcmd.write_u32_at!(bs_desc.as_ptr, 36_u64, 1_u32)  # BlendOpAlpha = ADD -> 0
  bs_desc[44] = 0x0F_u8                                # RenderTargetWriteMask = ALL
  mut bs_obj = Array[UInt8].filled(Mem.size_of[u_sm.Umd11BlendState](), 0_u8)
  u_t0.ddi_create_blend_state(h_dev, bs_desc.as_ptr, bs_obj.as_ptr, Ffi.null)
  assert(u_hcmd.read_u32_at(bs_obj.as_ptr, Mem.offset_of[u_sm.Umd11BlendState, :rt0_blend_enable]()) == 1_u32)
  assert(u_hcmd.read_u32_at(bs_obj.as_ptr, Mem.offset_of[u_sm.Umd11BlendState, :rt0_src_color]()) == 1_u32)
  assert(u_hcmd.read_u32_at(bs_obj.as_ptr, Mem.offset_of[u_sm.Umd11BlendState, :rt0_dst_color]()) == 7_u32)
  assert(u_hcmd.read_u32_at(bs_obj.as_ptr, Mem.offset_of[u_sm.Umd11BlendState, :rt0_write_mask]()) == 0x0F_u32)
  assert(u_sm.d3d11_blend_factor_to_vk(5_u32) == 6_u32)  # SRC_ALPHA -> 6
  assert(u_sm.d3d11_blend_op_to_vk(2_u32) == 1_u32)      # SUBTRACT -> 1

  # 4g. BulkArena chunk limit regression (prevents 1080p 8.29 MB & 1 MiB+8B H2G spill quarantine!)
  assert(u_sm.effective_gpu_io_chunk_limit(0_u64) == u_sm.WOW64_INLINE_IO_CHUNK)
  assert(u_sm.effective_gpu_io_chunk_limit(65536_u64) == u_sm.WOW64_INLINE_IO_CHUNK)
  assert(u_sm.effective_gpu_io_chunk_limit(262144_u64) == 131008_u64)
  assert(u_sm.effective_gpu_io_chunk_limit(524288_u64) == 262080_u64)
  assert(u_sm.effective_gpu_io_chunk_limit(1048576_u64) == u_sm.BULK_SAFE_IO_CHUNK)
  assert(u_sm.effective_gpu_io_chunk_limit(16777216_u64) == u_sm.BULK_SAFE_IO_CHUNK)
  # Ensure 256 KiB chunk + 64B RPC header strictly fits in any 1 MiB+ BulkArena half-slot!
  assert(u_sm.effective_gpu_io_chunk_limit(1048576_u64) + 64_u64 <= 524288_u64)

  # 4h. D3D11_USAGE_DEFAULT buffer with pInitialDataUP == NULL MUST be host-visible (prevents black DWM CB/VB!)
  mut mip_cb = u_ddi.D3d10DdiMipInfo.new(TexelWidth: 256_u32, TexelHeight: 1_u32, TexelDepth: 1_u32, PhysicalWidth: 256_u32, PhysicalHeight: 1_u32, PhysicalDepth: 1_u32)
  mut cr_def_cb = u_ddi.D3d11DdiArgCreateResource.new(
    pMipInfoList: Mem.addr_of(mip_cb), pInitialDataUP: Ffi.null,
    ResourceDimension: u_ddi.D3D10DDIRESOURCE_BUFFER, Usage: u_ddi.D3D10_DDI_USAGE_DEFAULT,
    BindFlags: u_ddi.D3D10_DDI_BIND_CONSTANT_BUFFER, MapFlags: 0_u32, MiscFlags: 0_u32,
    Format: 0_u32, SampleDesc: u_ddi.DxgiSampleDesc.new(Count: 1_u32, Quality: 0_u32),
    MipLevels: 1_u32, ArraySize: 1_u32, pPrimaryDesc: Ffi.null,
    ByteStride: 0_u32, DecoderBufferType: 0_u32, TextureLayout: 0_u32
  )
  mut res_def_cb = Array[UInt8].filled(Mem.size_of[u_sm.Umd11Resource](), 0_u8)
  u_t0.ddi_create_resource(h_dev, Mem.addr_of(cr_def_cb), res_def_cb.as_ptr, Ffi.null)
  assert(u_hcmd.read_u32_at(res_def_cb.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :is_host_visible]()) == 1_u32)
  u_t0.ddi_destroy_resource(h_dev, res_def_cb.as_ptr)

  # 4i. SRV VkComponentSwizzle regression (A8_UNORM DirectWrite glyphs + B8G8R8X8 XRGB wallpaper; RTV/DSV identity!)
  assert(u_fmts.dxgi_view_swizzle_rgb(2_u32, u_fmts.DXGI_FORMAT_A8_UNORM) == u_fmts.VK_COMPONENT_SWIZZLE_ZERO)
  assert(u_fmts.dxgi_view_swizzle_a(2_u32, u_fmts.DXGI_FORMAT_A8_UNORM) == u_fmts.VK_COMPONENT_SWIZZLE_R)
  assert(u_fmts.dxgi_view_swizzle_rgb(2_u32, u_fmts.DXGI_FORMAT_B8G8R8X8_UNORM) == u_fmts.VK_COMPONENT_SWIZZLE_IDENTITY)
  assert(u_fmts.dxgi_view_swizzle_a(2_u32, u_fmts.DXGI_FORMAT_B8G8R8X8_UNORM) == u_fmts.VK_COMPONENT_SWIZZLE_ONE)
  assert(u_fmts.dxgi_view_swizzle_a(2_u32, u_fmts.DXGI_FORMAT_B8G8R8X8_UNORM_SRGB) == u_fmts.VK_COMPONENT_SWIZZLE_ONE)
  assert(u_fmts.dxgi_view_swizzle_rgb(1_u32, u_fmts.DXGI_FORMAT_A8_UNORM) == u_fmts.VK_COMPONENT_SWIZZLE_IDENTITY)
  assert(u_fmts.dxgi_view_swizzle_a(1_u32, u_fmts.DXGI_FORMAT_A8_UNORM) == u_fmts.VK_COMPONENT_SWIZZLE_IDENTITY)
  assert(u_fmts.dxgi_view_swizzle_a(1_u32, u_fmts.DXGI_FORMAT_B8G8R8X8_UNORM) == u_fmts.VK_COMPONENT_SWIZZLE_IDENTITY)
  assert(u_fmts.dxgi_view_swizzle_a(2_u32, u_fmts.DXGI_FORMAT_B8G8R8A8_UNORM) == u_fmts.VK_COMPONENT_SWIZZLE_IDENTITY)

  # 4j. Opened shared resource MUST start in VK_IMAGE_LAYOUT_GENERAL (1), NEVER UNDEFINED (0) (RTX DCC discard fix!)
  assert(u_hcmd.read_u32_at(res_open.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :vk_layout]()) == 1_u32)

  # 4k. Default BlendFactor MUST be (1.0, 1.0, 1.0, 1.0) on device init & NULL p_blend_factor (DWM opacity fix!)
  cp_bf = Ffi.ptr_add(h_dev, Mem.offset_of[u_sm.Umd11Device, :ctx]() + Mem.offset_of[u_sm.Umd11ContextState, :blend_factor]())
  assert(u_hcmd.read_u32_at(cp_bf, 0_u64) == 0x3F80_0000_u32)
  assert(u_hcmd.read_u32_at(cp_bf, 12_u64) == 0x3F80_0000_u32)
  mut custom_bf: FixedArray[UInt32, 4] = FixedArray.filled(0x3F00_0000_u32)
  u_t0.ddi_set_blend_state(h_dev, bs_obj.as_ptr, Mem.addr_of(custom_bf), 0xFFFF_FFFF_u32)
  assert(u_hcmd.read_u32_at(cp_bf, 0_u64) == 0x3F00_0000_u32)
  u_t0.ddi_set_blend_state(h_dev, Ffi.null, Ffi.null, 0xFFFF_FFFF_u32)
  assert(u_hcmd.read_u32_at(cp_bf, 0_u64) == 0x3F80_0000_u32)
  assert(u_hcmd.read_u32_at(cp_bf, 12_u64) == 0x3F80_0000_u32)

  # 4l. Sampler D3D10_DDI_SAMPLER_DESC address mode & filter parsing regression
  assert(u_sm.d3d11_address_mode_to_vk(1_u32) == 0_i32)  # WRAP -> REPEAT
  assert(u_sm.d3d11_address_mode_to_vk(2_u32) == 1_i32)  # MIRROR -> MIRRORED_REPEAT
  assert(u_sm.d3d11_address_mode_to_vk(3_u32) == 2_i32)  # CLAMP -> CLAMP_TO_EDGE
  assert(u_sm.d3d11_address_mode_to_vk(4_u32) == 3_i32)  # BORDER -> CLAMP_TO_BORDER
  assert(u_sm.d3d11_address_mode_to_vk(5_u32) == 4_i32)  # MIRROR_ONCE -> MIRROR_CLAMP_TO_EDGE
  mut samp_desc = Array[UInt8].filled(56_u64, 0_u8)
  u_hcmd.write_u32_at!(samp_desc.as_ptr, 0_u64, 0x15_u32) # MIN_MAG_MIP_LINEAR
  u_hcmd.write_u32_at!(samp_desc.as_ptr, 4_u64, 3_u32)    # CLAMP
  u_hcmd.write_u32_at!(samp_desc.as_ptr, 8_u64, 3_u32)    # CLAMP
  u_hcmd.write_u32_at!(samp_desc.as_ptr, 12_u64, 3_u32)   # CLAMP
  u_hcmd.write_u32_at!(samp_desc.as_ptr, 20_u64, 4_u32)   # MaxAnisotropy = 4
  mut samp_obj = Array[UInt8].filled(Mem.size_of[u_sm.Umd11SamplerState](), 0_u8)
  u_t0.ddi_create_sampler(h_dev, samp_desc.as_ptr, samp_obj.as_ptr, Ffi.null)
  assert(u_hcmd.read_u32_at(samp_obj.as_ptr, Mem.offset_of[u_sm.Umd11SamplerState, :filter]()) == 0x15_u32)
  assert(u_hcmd.read_u32_at(samp_obj.as_ptr, Mem.offset_of[u_sm.Umd11SamplerState, :addr_u]()) == 3_u32)
  assert(u_hcmd.read_u32_at(samp_obj.as_ptr, Mem.offset_of[u_sm.Umd11SamplerState, :max_anisotropy]()) == 4_u32)
  u_t0.ddi_destroy_sampler(h_dev, samp_obj.as_ptr)

  # 4m. Dynamic Texture2D (A8_UNORM DirectWrite glyph atlas / wallpaper) Map/Unmap regression
  mut mip_a8 = u_ddi.D3d10DdiMipInfo.new(TexelWidth: 128_u32, TexelHeight: 64_u32, TexelDepth: 1_u32, PhysicalWidth: 128_u32, PhysicalHeight: 64_u32, PhysicalDepth: 1_u32)
  mut cr_dyn_tex = u_ddi.D3d11DdiArgCreateResource.new(
    pMipInfoList: Mem.addr_of(mip_a8), pInitialDataUP: Ffi.null,
    ResourceDimension: u_ddi.D3D10DDIRESOURCE_TEXTURE2D, Usage: u_ddi.D3D10_DDI_USAGE_DYNAMIC,
    BindFlags: u_ddi.D3D10_DDI_BIND_SHADER_RESOURCE, MapFlags: 2_u32, MiscFlags: 0_u32,
    Format: u_fmts.DXGI_FORMAT_A8_UNORM, SampleDesc: u_ddi.DxgiSampleDesc.new(Count: 1_u32, Quality: 0_u32),
    MipLevels: 1_u32, ArraySize: 1_u32, pPrimaryDesc: Ffi.null,
    ByteStride: 0_u32, DecoderBufferType: 0_u32, TextureLayout: 0_u32
  )
  mut res_dyn_tex = Array[UInt8].filled(Mem.size_of[u_sm.Umd11Resource](), 0_u8)
  u_t0.ddi_create_resource(h_dev, Mem.addr_of(cr_dyn_tex), res_dyn_tex.as_ptr, Ffi.null)
  assert(u_hcmd.read_u32_at(res_dyn_tex.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :is_buffer]()) == 0_u32)
  assert(u_hcmd.read_u32_at(res_dyn_tex.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :a8_swizzle]()) == 1_u32)
  mut mapped_a8 = u_ddi.D3d10DdiMappedSubresource.new(pData: Ffi.null, RowPitch: 0_u32, DepthPitch: 0_u32)
  u_t0.ddi_resource_map(h_dev, res_dyn_tex.as_ptr, 0_u32, u_ddi.D3D10_DDI_MAP_WRITE_DISCARD, 0_u32, Mem.addr_of(mapped_a8))
  assert(!Ffi.null?(mapped_a8.pData) && mapped_a8.RowPitch >= 128_u32)
  u_t0.ddi_resource_unmap(h_dev, res_dyn_tex.as_ptr, 0_u32)
  assert(Ffi.null?(u_hcmd.read_ptr_at(res_dyn_tex.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :map_cpu_ptr]())))
  u_t0.ddi_destroy_resource(h_dev, res_dyn_tex.as_ptr)

  # 4n. *SetShaderWithIfaces MUST bind h_shader into StageBindings.shader (Direct2D/dwmcore dynamic linkage!)
  mut fake_ps_if = Array[UInt8].filled(Mem.size_of[u_sm.Umd11Shader](), 0_u8)
  mut fake_vs_if = Array[UInt8].filled(Mem.size_of[u_sm.Umd11Shader](), 0_u8)
  u_t12.ddi_ps_set_shader_with_ifaces(h_dev, fake_ps_if.as_ptr, 0_u32, Ffi.null, Ffi.null)
  u_t12.ddi_vs_set_shader_with_ifaces(h_dev, fake_vs_if.as_ptr, 0_u32, Ffi.null, Ffi.null)
  ps_sh_off = Mem.offset_of[u_sm.Umd11Device, :ctx]() + Mem.offset_of[u_sm.Umd11ContextState, :ps]() + Mem.offset_of[u_sm.StageBindings, :shader]()
  vs_sh_off = Mem.offset_of[u_sm.Umd11Device, :ctx]() + Mem.offset_of[u_sm.Umd11ContextState, :vs]() + Mem.offset_of[u_sm.StageBindings, :shader]()
  assert(u_hcmd.read_ptr_at(h_dev, ps_sh_off) == fake_ps_if.as_ptr)
  assert(u_hcmd.read_ptr_at(h_dev, vs_sh_off) == fake_vs_if.as_ptr)
  u_t12.ddi_ps_set_shader_with_ifaces(h_dev, Ffi.null, 0_u32, Ffi.null, Ffi.null)
  u_t12.ddi_vs_set_shader_with_ifaces(h_dev, Ffi.null, 0_u32, Ffi.null, Ffi.null)
  assert(Ffi.null?(u_hcmd.read_ptr_at(h_dev, ps_sh_off)))
  assert(Ffi.null?(u_hcmd.read_ptr_at(h_dev, vs_sh_off)))

  # 5. Destroy all 3 resources + device -> MUST invoke pfnDeallocateCb (x3) and pfnDestroyContextCb (x1)!
  u_t0.ddi_destroy_resource(h_dev, res_prim.as_ptr)
  u_t0.ddi_destroy_resource(h_dev, res_sh.as_ptr)
  u_t0.ddi_destroy_resource(h_dev, res_open.as_ptr)
  assert(trusted(reason: "verify pfnDeallocateCb invoked 3 times") do TEST_DEALLOC_CALLS end == 3_u32)
  u_t0.ddi_destroy_device(h_dev)
  assert(trusted(reason: "verify pfnDestroyContextCb invoked") do TEST_DESTROY_CTX_CALLS end == 1_u32)
  assert(u_adp.umd11_close_adapter(Mem.addr_of(adp_obj)) == u_ddi.S_OK)

  # 6. Verify UpdateSubresourceUP sub-box, mip-level, array-layer & BC block-row math (Explorer.EXE #818 fix!)
  mut glyph_box = u_ddi.D3d10DdiBox.new(left: 64_i32, top: 128_i32, front: 0_i32, right: 96_i32, bottom: 160_i32, back: 1_i32)
  r_glyph = u_t0.calc_subres_upload_region(2048_u32, 2048_u32, 1_u32, 1_u32, u_fmts.DXGI_FORMAT_B8G8R8A8_UNORM, 0_u32, Mem.addr_of(glyph_box))
  assert(r_glyph.valid == 1_u32 && r_glyph.box_x == 64_i32 && r_glyph.box_y == 128_i32 && r_glyph.box_w == 32_u32 && r_glyph.box_h == 32_u32)
  assert(r_glyph.copy_row_bytes == 128_u64 && r_glyph.copy_rows == 32_u64 && r_glyph.total_bytes == 4096_u64)

  # BC7 mip 2 of 256x128 => 64x32 => 16x8 blocks => 256 B/row * 8 block rows = 2048 B
  r_bc7 = u_t0.calc_subres_upload_region(256_u32, 128_u32, 4_u32, 3_u32, u_fmts.DXGI_FORMAT_BC7_UNORM, 10_u32, Ffi.null)
  assert(r_bc7.valid == 1_u32 && r_bc7.mip_level == 2_u32 && r_bc7.array_layer == 2_u32)
  assert(r_bc7.box_w == 64_u32 && r_bc7.box_h == 32_u32 && r_bc7.copy_row_bytes == 256_u64 && r_bc7.copy_rows == 8_u64 && r_bc7.total_bytes == 2048_u64)

  # Out-of-bounds box must be rejected cleanly (valid == 0)
  mut oob_box = u_ddi.D3d10DdiBox.new(left: 0_i32, top: 0_i32, front: 0_i32, right: 65_i32, bottom: 32_i32, back: 1_i32)
  r_oob = u_t0.calc_subres_upload_region(256_u32, 128_u32, 4_u32, 1_u32, u_fmts.DXGI_FORMAT_R8G8B8A8_UNORM, 2_u32, Mem.addr_of(oob_box))
  assert(r_oob.valid == 0_u32)

  # WoW64 inline-only 3 KiB chunking (`#839`/`#840`): 16 KiB staging Map readback splits into 5*3072 + 1024
  assert(u_sm.WOW64_INLINE_IO_CHUNK == 3072_u64)
  mut rem: UInt64 = 16384_u64
  mut chunks: UInt32 = 0_u32
  mut total: UInt64 = 0_u64
  while rem > 0_u64
    c = u_sm.gpu_io_chunk_len(rem, u_sm.WOW64_INLINE_IO_CHUNK)
    assert(c > 0_u64 && c <= 3072_u64 && c <= rem)
    total += c
    rem -= c
    chunks += 1_u32
  end
  assert(total == 16384_u64)
  assert(chunks == 6_u32)

  # CopySubresourceRegion / NVRM Xid 39 regression (`#850`):
  # 32x32 staging buffer -> 960x576 glyph atlas MUST copy 32x32 at (dst_x, dst_y), NEVER 960x576!
  cr_atlas = u_t0.calc_tex_copy_region(
    32_u32, 32_u32, 1_u32, 1_u32, 0_u32,
    960_u32, 576_u32, 1_u32, 1_u32, 0_u32,
    64_u32, 32_u32, Ffi.null, u_fmts.DXGI_FORMAT_B8G8R8A8_UNORM
  )
  assert(cr_atlas.valid == 1_u32)
  assert(cr_atlas.copy_w == 32_u32 && cr_atlas.copy_h == 32_u32)
  assert(cr_atlas.dst_x == 64_i32 && cr_atlas.dst_y == 32_i32)
  assert(u_t0.buf_copy_span_valid?(0_u64, 32_u64, 128_u64, 128_u64, 4096_u64))
  assert(!u_t0.buf_copy_span_valid?(0_u64, 576_u64, 3840_u64, 3840_u64, 4096_u64))
  # Sub-box copy + mip selection + OOB dst rejection
  mut sb = u_ddi.D3d10DdiBox.new(left: 4_i32, top: 8_i32, front: 0_i32, right: 20_i32, bottom: 24_i32, back: 1_i32)
  cr_box = u_t0.calc_tex_copy_region(
    64_u32, 64_u32, 2_u32, 1_u32, 1_u32,
    640_u32, 384_u32, 1_u32, 1_u32, 0_u32,
    100_u32, 50_u32, Mem.addr_of(sb), u_fmts.DXGI_FORMAT_R8_UNORM
  )
  assert(cr_box.valid == 1_u32 && cr_box.src_mip == 1_u32 && cr_box.src_x == 4_i32 && cr_box.src_y == 8_i32)
  assert(cr_box.copy_w == 16_u32 && cr_box.copy_h == 16_u32 && cr_box.dst_x == 100_i32 && cr_box.dst_y == 50_i32)
  cr_oob = u_t0.calc_tex_copy_region(
    32_u32, 32_u32, 1_u32, 1_u32, 0_u32,
    64_u32, 64_u32, 1_u32, 1_u32, 0_u32,
    64_u32, 0_u32, Ffi.null, u_fmts.DXGI_FORMAT_R8G8B8A8_UNORM
  )
  assert(cr_oob.valid == 0_u32)
end

def main -> Int32
  test.describe("Helios UMD11 (D3D11.1 + DXGI 1.5 WDDM 2.x)") do |mut s|
    s.it!("cross-ABI layouts and helios-client-core contract parity") do
      test_cross_abi_and_client_core_parity!
    end
    s.it!("adapter version negotiation, all pfnGetCaps 0x1..0xE, and UmdAllowList") do
      test_adapter_versions_caps_and_allowlist!
    end
    s.it!("all 168 D3DWDDM2_0 + 21 DXGI1_4 non-NULL slots and Tier 0/1/2 + DXGI lifecycle") do
      trusted(reason: "exercise full D3D11.1/WDDM2.0 + DXGI 1.4/1.5 raw DDI callbacks on test buffers") do
        test_full_device_tables_and_tier0_1_2_dxgi!
      end
    end
    s.it!("real SM4->SPIR-V compiler hook (gradient VS+PS), InputLayout & Map/Unmap bounce window") do
      trusted(reason: "exercise real helios-shader-compiler DDI hook, InputLayout & zero-leak Map/Unmap") do
        test_shader_hook_input_layout_and_map_unmap!
      end
    end
    s.it!("live KMD pfnEscapeCb SHM attach, VkGpuClient session (0x0004+0x0105) & clean detach") do
      trusted(reason: "exercise live helios-client-core KMD escape + VkGpuClient SHM RPC end-to-end") do
        test_live_kmd_escape_and_shm_cmdring!
      end
    end
    s.it!("500-iteration deterministic PRNG fuzzer") do
      test_prng_fuzzer!
    end
    s.it!("WDDM 2.x pfnCreateContextVirtualCb, pfnAllocateCb/DeallocateCb, OpenResource & pfnPresentCb") do
      trusted(reason: "exercise live WDDM 2.x KMD allocation, context, OpenResource & DXGI PresentCb wiring") do
        test_wddm_kmd_alloc_open_context_and_dxgi_present_cb!
      end
    end
  end
  0_i32
end

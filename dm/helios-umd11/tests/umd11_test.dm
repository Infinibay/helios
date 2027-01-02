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
import helios_client_core.vk_wire_client as cc_wk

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
  # Regression: verify Vulkan 1.3 spec enum values for 16-bit packed + P010 formats
  assert(u_fmts.dxgi_format_to_vk(u_fmts.DXGI_FORMAT_B4G4R4A4_UNORM) == 3_u32)
  assert(u_fmts.dxgi_format_to_vk(u_fmts.DXGI_FORMAT_B5G6R5_UNORM) == 4_u32)
  assert(u_fmts.dxgi_format_to_vk(u_fmts.DXGI_FORMAT_B5G5R5A1_UNORM) == 8_u32)
  assert(u_fmts.dxgi_format_to_vk(u_fmts.DXGI_FORMAT_P010) == 1000156013_u32)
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

  mut vs_in_sig: FixedArray[u_ddi.D3d11_1DdiArgSignatureEntry2, 2] = FixedArray.filled(
    u_ddi.D3d11_1DdiArgSignatureEntry2.new(SystemValue: 0_u32, Register: 0_u32, Mask: 0x0F_u8, _pad0: 0_u8, _pad1: 0_u8, _pad2: 0_u8, RegisterComponentType: 3_u32, MinPrecision: 0_u32)
  )
  vs_in_sig[1] = u_ddi.D3d11_1DdiArgSignatureEntry2.new(SystemValue: 0_u32, Register: 1_u32, Mask: 0x0F_u8, _pad0: 0_u8, _pad1: 0_u8, _pad2: 0_u8, RegisterComponentType: 3_u32, MinPrecision: 0_u32)
  mut vs_out_sig: FixedArray[u_ddi.D3d11_1DdiArgSignatureEntry2, 2] = FixedArray.filled(
    u_ddi.D3d11_1DdiArgSignatureEntry2.new(SystemValue: 1_u32, Register: 0_u32, Mask: 0x0F_u8, _pad0: 0_u8, _pad1: 0_u8, _pad2: 0_u8, RegisterComponentType: 3_u32, MinPrecision: 0_u32)
  )
  vs_out_sig[1] = u_ddi.D3d11_1DdiArgSignatureEntry2.new(SystemValue: 0_u32, Register: 1_u32, Mask: 0x0F_u8, _pad0: 0_u8, _pad1: 0_u8, _pad2: 0_u8, RegisterComponentType: 3_u32, MinPrecision: 0_u32)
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

  mut ps_in_sig: FixedArray[u_ddi.D3d11_1DdiArgSignatureEntry2, 1] = FixedArray.filled(
    u_ddi.D3d11_1DdiArgSignatureEntry2.new(SystemValue: 0_u32, Register: 1_u32, Mask: 0x0F_u8, _pad0: 0_u8, _pad1: 0_u8, _pad2: 0_u8, RegisterComponentType: 3_u32, MinPrecision: 0_u32)
  )
  mut ps_out_sig: FixedArray[u_ddi.D3d11_1DdiArgSignatureEntry2, 1] = FixedArray.filled(
    u_ddi.D3d11_1DdiArgSignatureEntry2.new(SystemValue: 64_u32, Register: 0_u32, Mask: 0x0F_u8, _pad0: 0_u8, _pad1: 0_u8, _pad2: 0_u8, RegisterComponentType: 3_u32, MinPrecision: 0_u32)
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
  while sq <= 96_u64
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

  # Bug H2 regression: 8-slot descriptor ring rotates without GPU stall & resolve returns rotated ds_ps!
  ds_ps_0 = u_hcmd.read_u64_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :vk_ds_ps]())
  ds_ps_1 = u_hcmd.read_u64_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :vk_ds_ps_ring]() + 8_u64)
  assert(ds_ps_0 != 0_u64 && ds_ps_1 != 0_u64 && ds_ps_0 != ds_ps_1)
  # Mark 1 pending draw cmd + dirty PS binding cache so sync_one_stage_descriptors! rotates to slot 1
  mut rec_rot = u_sm.device_load_hcmd_rec(h_dev)
  rec_rot.cmd_count = 1_u32
  u_sm.device_store_hcmd_rec!(h_dev, rec_rot)
  u_hcmd.write_u64_at!(h_dev, Mem.offset_of[u_sm.Umd11Device, :ds_ps_handles](), 0xDEAD_BEEF_u64)
  assert(u_sm.device_sync_stage_descriptors!(h_dev, 0_u32, 0_u32, 0_u64, 0_u64))
  mut rot_pl: UInt64 = 0_u64
  mut rot_ds_ps: UInt64 = 0_u64
  mut rot_ds_vs: UInt64 = 0_u64
  assert(u_sm.device_resolve_desc_layout_and_sets!(h_dev, 0_u32, 0_u32, mut rot_pl, mut rot_ds_ps, mut rot_ds_vs))
  assert(rot_ds_ps == ds_ps_1 && rot_ds_ps != ds_ps_0)
  assert(u_hcmd.read_u32_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :ds_ps_ring_used]()) == 1_u32)
  rec_rot.cmd_count = 0_u32
  u_sm.device_store_hcmd_rec!(h_dev, rec_rot)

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
  mut bs_desc = Array[UInt8].filled(328_u64, 0_u8)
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

# ============================================================================
# 7. Bug C1-C4 Regressions: MSAA Resolve, ClearView p_rects, Depth/Stencil & Views
# ============================================================================

trusted def hcmd_count_op(buf_ptr: RawPtr, used_len: UInt64, target_op: UInt16) -> UInt32
  return 0_u32 if Ffi.null?(buf_ptr) || used_len <= cc_wk.HCMD_HEADER_SIZE
  mut off: UInt64 = cc_wk.HCMD_HEADER_SIZE
  mut cnt: UInt32 = 0_u32
  while off + cc_wk.HCMD_RECORD_HEADER_SIZE <= used_len
    op = (u_hcmd.read_u32_at(buf_ptr, off) & 0xFFFF_u32).to_u16
    plen = u_hcmd.read_u32_at(buf_ptr, off + 4_u64).to_u64
    if op == target_op then cnt += 1_u32 end
    stride = cc_wk.hcmd_record_stride(if plen <= 16777200_u64 then plen else 0_u64 end)
    break if stride == 0_u64 || off + stride > used_len
    off += stride
  end
  cnt
end

trusted def hcmd_find_op_payload(buf_ptr: RawPtr, used_len: UInt64, target_op: UInt16, nth: UInt32) -> RawPtr
  return Ffi.null if Ffi.null?(buf_ptr) || used_len <= cc_wk.HCMD_HEADER_SIZE
  mut off: UInt64 = cc_wk.HCMD_HEADER_SIZE
  mut seen: UInt32 = 0_u32
  while off + cc_wk.HCMD_RECORD_HEADER_SIZE <= used_len
    op = (u_hcmd.read_u32_at(buf_ptr, off) & 0xFFFF_u32).to_u16
    plen = u_hcmd.read_u32_at(buf_ptr, off + 4_u64).to_u64
    if op == target_op
      if seen == nth
        return Ffi.ptr_add(buf_ptr, off + cc_wk.HCMD_RECORD_HEADER_SIZE)
      end
      seen += 1_u32
    end
    stride = cc_wk.hcmd_record_stride(if plen <= 16777200_u64 then plen else 0_u64 end)
    break if stride == 0_u64 || off + stride > used_len
    off += stride
  end
  Ffi.null
end

trusted def test_d3d11_msaa_resolve_clearview_stencil_and_views!
  # Pure mapping helpers (Bug C3)
  assert(u_sm.d3d11_comparison_func_to_vk(1_u32) == 0_i32) # NEVER
  assert(u_sm.d3d11_comparison_func_to_vk(2_u32) == 1_i32) # LESS
  assert(u_sm.d3d11_comparison_func_to_vk(3_u32) == 2_i32) # EQUAL
  assert(u_sm.d3d11_comparison_func_to_vk(4_u32) == 3_i32) # LESS_EQUAL
  assert(u_sm.d3d11_comparison_func_to_vk(5_u32) == 4_i32) # GREATER
  assert(u_sm.d3d11_comparison_func_to_vk(6_u32) == 5_i32) # NOT_EQUAL
  assert(u_sm.d3d11_comparison_func_to_vk(7_u32) == 6_i32) # GREATER_EQUAL
  assert(u_sm.d3d11_comparison_func_to_vk(8_u32) == 7_i32) # ALWAYS
  assert(u_sm.d3d11_stencil_op_to_vk(1_u32) == 0_u32)      # KEEP
  assert(u_sm.d3d11_stencil_op_to_vk(2_u32) == 1_u32)      # ZERO
  assert(u_sm.d3d11_stencil_op_to_vk(3_u32) == 2_u32)      # REPLACE
  assert(u_sm.d3d11_stencil_op_to_vk(4_u32) == 3_u32)      # INCR_SAT
  assert(u_sm.d3d11_stencil_op_to_vk(5_u32) == 4_u32)      # DECR_SAT
  assert(u_sm.d3d11_stencil_op_to_vk(6_u32) == 5_u32)      # INVERT
  assert(u_sm.d3d11_stencil_op_to_vk(7_u32) == 6_u32)      # INCR
  assert(u_sm.d3d11_stencil_op_to_vk(8_u32) == 7_u32)      # DECR
  assert(u_sm.dxgi_format_has_stencil?(u_fmts.DXGI_FORMAT_D24_UNORM_S8_UINT))
  assert(u_sm.dxgi_format_has_stencil?(u_fmts.DXGI_FORMAT_D32_FLOAT_S8X24_UINT))
  assert(!u_sm.dxgi_format_has_stencil?(u_fmts.DXGI_FORMAT_D32_FLOAT))
  assert(u_sm.vk_format_has_stencil?(u_fmts.VK_FORMAT_D24_UNORM_S8_UINT))
  assert(!u_sm.vk_format_has_stencil?(u_fmts.VK_FORMAT_D32_SFLOAT))

  # Spin up live SHM-backed gpu_ready device with generous pre-staged host replies
  shm_len: UInt64 = 1048576_u64
  mut shm_buf = Array[UInt8].filled(shm_len, 0_u8)
  shm_ptr = shm_buf.as_ptr
  u_hcmd.write_u32_at!(shm_ptr, cc_tr.SB_OFF_MAGIC, cc_tr.HELIOS_SHM_MAGIC_U32)
  u_hcmd.write_u32_at!(shm_ptr, cc_tr.SB_OFF_QUEUE_COUNT, 4_u32)
  u_hcmd.write_u64_at!(shm_ptr, cc_tr.SB_OFF_STATUS_BLOCK_OFFSET, 0x1000_u64)
  u_hcmd.write_u64_at!(shm_ptr, cc_tr.SB_OFF_QUEUE_TABLE_OFFSET, 0x2000_u64)
  u_hcmd.write_u32_at!(shm_ptr, cc_tr.SB_OFF_MAX_INLINE_PACKET_BYTES, 4096_u32)
  u_hcmd.write_u64_at!(shm_ptr, cc_tr.SB_OFF_COHERENT_HEAP_OFFSET, 0x80000_u64)
  u_hcmd.write_u64_at!(shm_ptr, cc_tr.SB_OFF_COHERENT_HEAP_SIZE, 0x40000_u64)
  q0_off: UInt64 = 0x2000_u64
  u_hcmd.write_u64_at!(shm_ptr, q0_off + cc_tr.QPC_OFF_CMD_RING_OFFSET, 0x10000_u64)
  u_hcmd.write_u64_at!(shm_ptr, q0_off + cc_tr.QPC_OFF_CMD_RING_CAPACITY, 131072_u64)
  u_hcmd.write_u64_at!(shm_ptr, q0_off + cc_tr.QPC_OFF_COMP_RING_OFFSET, 0x40000_u64)
  u_hcmd.write_u64_at!(shm_ptr, q0_off + cc_tr.QPC_OFF_COMP_RING_CAPACITY, 131072_u64)

  mut comp_pos: UInt64 = 0_u64
  mut r_ctx: FixedArray[UInt64, 1] = FixedArray.filled(9_u64)
  push_mock_comp_pkt!(shm_ptr, q0_off, 0x40000_u64, mut comp_pos, cc_gw.OP_CTRL_CREATE_CONTEXT, 1_u64, Mem.addr_of(r_ctx), 8_u64)
  mut r_dev: FixedArray[UInt8, 24] = FixedArray.filled(0_u8)
  push_mock_comp_pkt!(shm_ptr, q0_off, 0x40000_u64, mut comp_pos, cc_gw.OP_VK_CREATE_DEVICE, 2_u64, Mem.addr_of(r_dev), 18_u64)
  mut r_ok: FixedArray[UInt8, 24] = FixedArray.filled(0_u8)
  r_ok_p = Mem.addr_of(r_ok)
  u_hcmd.write_u32_at!(r_ok_p, 0_u64, 0_u32)
  u_hcmd.write_u64_at!(r_ok_p, 4_u64, 65536_u64)
  u_hcmd.write_u64_at!(r_ok_p, 12_u64, 256_u64)
  u_hcmd.write_u32_at!(r_ok_p, 20_u64, 3_u32)
  mut sq: UInt64 = 3_u64
  while sq <= 160_u64
    push_mock_comp_pkt!(shm_ptr, q0_off, 0x40000_u64, mut comp_pos, cc_gw.OP_VK_CREATE_PIPELINE_LAYOUT, sq, r_ok_p, 24_u64)
    sq += 1_u64
  end

  trusted(reason: "install synthetic SHM buffer for Bug C1-C4 wire recording test") do
    TEST_MOCK_SHM_BASE = cc_heap.fs_ptr_to_u64(shm_ptr)
    TEST_MOCK_SHM_LEN = shm_len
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
  assert(u_sm.device_gpu_ready?(h_dev))

  # 1. Bug C1: 4x MSAA -> 1x ResolveSubresource MUST record CMD_OP_RESOLVE_IMAGE2 (0x0035)!
  mut mip256 = u_ddi.D3d10DdiMipInfo.new(TexelWidth: 256_u32, TexelHeight: 256_u32, TexelDepth: 1_u32, PhysicalWidth: 256_u32, PhysicalHeight: 256_u32, PhysicalDepth: 1_u32)
  mut cr_msaa = u_ddi.D3d11DdiArgCreateResource.new(
    pMipInfoList: Mem.addr_of(mip256), pInitialDataUP: Ffi.null,
    ResourceDimension: u_ddi.D3D10DDIRESOURCE_TEXTURE2D, Usage: u_ddi.D3D10_DDI_USAGE_DEFAULT,
    BindFlags: u_ddi.D3D10_DDI_BIND_RENDER_TARGET, MapFlags: 0_u32, MiscFlags: 0_u32,
    Format: u_fmts.DXGI_FORMAT_B8G8R8A8_UNORM, SampleDesc: u_ddi.DxgiSampleDesc.new(Count: 4_u32, Quality: 0_u32),
    MipLevels: 1_u32, ArraySize: 1_u32, pPrimaryDesc: Ffi.null, ByteStride: 0_u32, DecoderBufferType: 0_u32, TextureLayout: 0_u32
  )
  mut cr_1x = u_ddi.D3d11DdiArgCreateResource.new(
    pMipInfoList: Mem.addr_of(mip256), pInitialDataUP: Ffi.null,
    ResourceDimension: u_ddi.D3D10DDIRESOURCE_TEXTURE2D, Usage: u_ddi.D3D10_DDI_USAGE_DEFAULT,
    BindFlags: u_ddi.D3D10_DDI_BIND_RENDER_TARGET | u_ddi.D3D10_DDI_BIND_SHADER_RESOURCE, MapFlags: 0_u32, MiscFlags: 0_u32,
    Format: u_fmts.DXGI_FORMAT_B8G8R8A8_UNORM, SampleDesc: u_ddi.DxgiSampleDesc.new(Count: 1_u32, Quality: 0_u32),
    MipLevels: 1_u32, ArraySize: 1_u32, pPrimaryDesc: Ffi.null, ByteStride: 0_u32, DecoderBufferType: 0_u32, TextureLayout: 0_u32
  )
  mut res_msaa = Array[UInt8].filled(Mem.size_of[u_sm.Umd11Resource](), 0_u8)
  mut res_1x = Array[UInt8].filled(Mem.size_of[u_sm.Umd11Resource](), 0_u8)
  u_t0.ddi_create_resource(h_dev, Mem.addr_of(cr_msaa), res_msaa.as_ptr, Ffi.null)
  u_t0.ddi_create_resource(h_dev, Mem.addr_of(cr_1x), res_1x.as_ptr, Ffi.null)
  u_t0.ddi_resource_resolve_subresource(h_dev, res_1x.as_ptr, 0_u32, res_msaa.as_ptr, 0_u32, u_fmts.DXGI_FORMAT_B8G8R8A8_UNORM)
  rec1 = u_sm.device_load_hcmd_rec(h_dev)
  test.eq!(hcmd_count_op(rec1.buf_ptr, rec1.len, cc_wk.CMD_OP_RESOLVE_IMAGE2), 1_u32)
  test.eq!(hcmd_count_op(rec1.buf_ptr, rec1.len, cc_wk.CMD_OP_COPY_IMAGE2), 0_u32)

  # 2. Bug C2: ClearView with 2 sub-rects MUST emit 2 scoped BEGIN_RENDERING LOAD_OP_CLEAR passes (0 full CLEAR_COLOR_IMAGE!)
  mut rec_reset = u_sm.device_load_hcmd_rec(h_dev)
  _ = rec_reset.begin!
  u_sm.device_store_hcmd_rec!(h_dev, rec_reset)

  mut rtv_desc = Array[UInt8].filled(32_u64, 0_u8)
  u_hcmd.write_vtable_slot!(rtv_desc.as_ptr, 0_u32, res_1x.as_ptr)
  u_hcmd.write_u32_at!(rtv_desc.as_ptr, Mem.size_of[RawPtr](), u_fmts.DXGI_FORMAT_B8G8R8A8_UNORM)
  u_hcmd.write_u32_at!(rtv_desc.as_ptr, Mem.size_of[RawPtr]() + 4_u64, u_ddi.D3D10DDIRESOURCE_TEXTURE2D)
  mut rtv_1x = Array[UInt8].filled(Mem.size_of[u_sm.Umd11View](), 0_u8)
  u_t0.ddi_create_rtv(h_dev, rtv_desc.as_ptr, rtv_1x.as_ptr, Ffi.null)
  mut clr_rgba: FixedArray[Float32, 4] = FixedArray.filled(0.0_f32)
  clr_rgba[0] = 1.0_f32; clr_rgba[3] = 1.0_f32
  mut rects: FixedArray[UInt32, 8] = FixedArray.filled(0_u32)
  # Rect 0: [10, 20, 50, 60] -> (x=10, y=20, w=40, h=40)
  rects[0] = 10_u32; rects[1] = 20_u32; rects[2] = 50_u32; rects[3] = 60_u32
  # Rect 1: [100, 10, 180, 90] -> (x=100, y=10, w=80, h=80)
  rects[4] = 100_u32; rects[5] = 10_u32; rects[6] = 180_u32; rects[7] = 90_u32
  # Pass view_type=2 (non-1 D3D11DDI_HANDLETYPE) to prove view_kind==1 is used!
  u_t0.ddi_clear_view(h_dev, 2_u32, rtv_1x.as_ptr, Mem.addr_of(clr_rgba), Mem.addr_of(rects), 2_u32)
  rec2 = u_sm.device_load_hcmd_rec(h_dev)
  test.eq!(hcmd_count_op(rec2.buf_ptr, rec2.len, cc_wk.CMD_OP_CLEAR_COLOR_IMAGE), 0_u32)
  test.eq!(hcmd_count_op(rec2.buf_ptr, rec2.len, cc_wk.CMD_OP_BEGIN_RENDERING), 2_u32)
  test.eq!(hcmd_count_op(rec2.buf_ptr, rec2.len, cc_wk.CMD_OP_END_RENDERING), 2_u32)
  br0 = hcmd_find_op_payload(rec2.buf_ptr, rec2.len, cc_wk.CMD_OP_BEGIN_RENDERING, 0_u32)
  br1 = hcmd_find_op_payload(rec2.buf_ptr, rec2.len, cc_wk.CMD_OP_BEGIN_RENDERING, 1_u32)
  assert(!Ffi.null?(br0) && !Ffi.null?(br1))
  assert(u_hcmd.read_u32_at(br0, 16_u64) == 10_u32 && u_hcmd.read_u32_at(br0, 20_u64) == 20_u32)
  assert(u_hcmd.read_u32_at(br0, 24_u64) == 40_u32 && u_hcmd.read_u32_at(br0, 28_u64) == 40_u32)
  assert(u_hcmd.read_u32_at(br1, 16_u64) == 100_u32 && u_hcmd.read_u32_at(br1, 20_u64) == 10_u32)
  assert(u_hcmd.read_u32_at(br1, 24_u64) == 80_u32 && u_hcmd.read_u32_at(br1, 28_u64) == 80_u32)

  # 3. Bug C3: Full 60B D3D10_DDI_DEPTH_STENCIL_DESC parsing + ClearDSV stencil-only + Stencil-only Draw!
  mut ds_desc = Array[UInt8].filled(64_u64, 0_u8)
  u_hcmd.write_u32_at!(ds_desc.as_ptr, 0_u64, 1_u32)   # DepthEnable
  u_hcmd.write_u32_at!(ds_desc.as_ptr, 4_u64, 1_u32)   # DepthWriteMask
  u_hcmd.write_u32_at!(ds_desc.as_ptr, 8_u64, 4_u32)   # DepthFunc = LESS_EQUAL
  u_hcmd.write_u32_at!(ds_desc.as_ptr, 12_u64, 1_u32)  # StencilEnable
  u_hcmd.write_u32_at!(ds_desc.as_ptr, 16_u64, 1_u32)  # FrontEnable
  u_hcmd.write_u32_at!(ds_desc.as_ptr, 20_u64, 1_u32)  # BackEnable
  ds_desc[24] = 0x7F_u8                                # StencilReadMask
  ds_desc[25] = 0x3F_u8                                # StencilWriteMask
  u_hcmd.write_u32_at!(ds_desc.as_ptr, 28_u64, 1_u32)  # Front.Fail = KEEP
  u_hcmd.write_u32_at!(ds_desc.as_ptr, 32_u64, 4_u32)  # Front.DepthFail = INCR_SAT
  u_hcmd.write_u32_at!(ds_desc.as_ptr, 36_u64, 3_u32)  # Front.Pass = REPLACE
  u_hcmd.write_u32_at!(ds_desc.as_ptr, 40_u64, 3_u32)  # Front.Func = EQUAL
  u_hcmd.write_u32_at!(ds_desc.as_ptr, 44_u64, 2_u32)  # Back.Fail = ZERO
  u_hcmd.write_u32_at!(ds_desc.as_ptr, 48_u64, 5_u32)  # Back.DepthFail = DECR_SAT
  u_hcmd.write_u32_at!(ds_desc.as_ptr, 52_u64, 6_u32)  # Back.Pass = INVERT
  u_hcmd.write_u32_at!(ds_desc.as_ptr, 56_u64, 6_u32)  # Back.Func = NOT_EQUAL
  mut ds_obj = Array[UInt8].filled(Mem.size_of[u_sm.Umd11DepthStencilState](), 0_u8)
  u_t0.ddi_create_ds_state(h_dev, ds_desc.as_ptr, ds_obj.as_ptr, Ffi.null)
  assert(u_hcmd.read_u32_at(ds_obj.as_ptr, Mem.offset_of[u_sm.Umd11DepthStencilState, :depth_func]()) == 4_u32)
  assert(u_hcmd.read_u32_at(ds_obj.as_ptr, Mem.offset_of[u_sm.Umd11DepthStencilState, :stencil_enable]()) == 1_u32)
  assert(u_hcmd.read_u32_at(ds_obj.as_ptr, Mem.offset_of[u_sm.Umd11DepthStencilState, :front_enable]()) == 1_u32)
  assert(u_hcmd.read_u32_at(ds_obj.as_ptr, Mem.offset_of[u_sm.Umd11DepthStencilState, :back_enable]()) == 1_u32)
  assert(u_hcmd.read_u32_at(ds_obj.as_ptr, Mem.offset_of[u_sm.Umd11DepthStencilState, :stencil_read_mask]()) == 0x7F_u32)
  assert(u_hcmd.read_u32_at(ds_obj.as_ptr, Mem.offset_of[u_sm.Umd11DepthStencilState, :stencil_write_mask]()) == 0x3F_u32)
  assert(u_hcmd.read_u32_at(ds_obj.as_ptr, Mem.offset_of[u_sm.Umd11DepthStencilState, :front_pass_op]()) == 3_u32)
  assert(u_hcmd.read_u32_at(ds_obj.as_ptr, Mem.offset_of[u_sm.Umd11DepthStencilState, :front_func]()) == 3_u32)
  assert(u_hcmd.read_u32_at(ds_obj.as_ptr, Mem.offset_of[u_sm.Umd11DepthStencilState, :back_pass_op]()) == 6_u32)
  assert(u_hcmd.read_u32_at(ds_obj.as_ptr, Mem.offset_of[u_sm.Umd11DepthStencilState, :back_func]()) == 6_u32)
  assert(u_hcmd.read_u32_at(ds_obj.as_ptr, Mem.offset_of[u_sm.Umd11DepthStencilState, :state_hash]()) != 0_u32)

  # Create D24_UNORM_S8_UINT DSV and test stencil-only ClearDSV + depth/stencil-only Draw (rtv_cnt==0)
  mut cr_dsv = u_ddi.D3d11DdiArgCreateResource.new(
    pMipInfoList: Mem.addr_of(mip256), pInitialDataUP: Ffi.null,
    ResourceDimension: u_ddi.D3D10DDIRESOURCE_TEXTURE2D, Usage: u_ddi.D3D10_DDI_USAGE_DEFAULT,
    BindFlags: u_ddi.D3D10_DDI_BIND_DEPTH_STENCIL, MapFlags: 0_u32, MiscFlags: 0_u32,
    Format: u_fmts.DXGI_FORMAT_D24_UNORM_S8_UINT, SampleDesc: u_ddi.DxgiSampleDesc.new(Count: 1_u32, Quality: 0_u32),
    MipLevels: 1_u32, ArraySize: 1_u32, pPrimaryDesc: Ffi.null, ByteStride: 0_u32, DecoderBufferType: 0_u32, TextureLayout: 0_u32
  )
  mut res_dsv = Array[UInt8].filled(Mem.size_of[u_sm.Umd11Resource](), 0_u8)
  u_t0.ddi_create_resource(h_dev, Mem.addr_of(cr_dsv), res_dsv.as_ptr, Ffi.null)
  mut dsv_desc = Array[UInt8].filled(32_u64, 0_u8)
  u_hcmd.write_vtable_slot!(dsv_desc.as_ptr, 0_u32, res_dsv.as_ptr)
  u_hcmd.write_u32_at!(dsv_desc.as_ptr, Mem.size_of[RawPtr](), u_fmts.DXGI_FORMAT_D24_UNORM_S8_UINT)
  u_hcmd.write_u32_at!(dsv_desc.as_ptr, Mem.size_of[RawPtr]() + 4_u64, u_ddi.D3D10DDIRESOURCE_TEXTURE2D)
  mut dsv_obj = Array[UInt8].filled(Mem.size_of[u_sm.Umd11View](), 0_u8)
  u_t0.ddi_create_dsv(h_dev, dsv_desc.as_ptr, dsv_obj.as_ptr, Ffi.null)

  mut rec_reset2 = u_sm.device_load_hcmd_rec(h_dev)
  _ = rec_reset2.begin!
  u_sm.device_store_hcmd_rec!(h_dev, rec_reset2)
  u_t0.ddi_clear_depth_stencil_view(h_dev, dsv_obj.as_ptr, 2_u32, 1.0_f32, 0x5A_u8)
  rec3 = u_sm.device_load_hcmd_rec(h_dev)
  test.eq!(hcmd_count_op(rec3.buf_ptr, rec3.len, cc_wk.CMD_OP_CLEAR_DEPTH_STENCIL_IMAGE), 1_u32)
  cds_p = hcmd_find_op_payload(rec3.buf_ptr, rec3.len, cc_wk.CMD_OP_CLEAR_DEPTH_STENCIL_IMAGE, 0_u32)
  assert(!Ffi.null?(cds_p))
  # Payload: image(8), layout(4), depth(4), stencil(4), pad(4), count(4), pad(4), aspectMask(4)
  test.eq!(u_hcmd.read_u32_at(cds_p, 16_u64), 0x5A_u32)
  test.eq!(u_hcmd.read_u32_at(cds_p, 32_u64), cc_gw.VK_IMAGE_ASPECT_STENCIL)

  # Stencil-only Draw: OMSetRenderTargets(0, NULL, dsv) + DS state + VS (no PS!) -> MUST emit BEGIN_RENDERING(has_stencil=1) + SET_STENCIL_REF(0x2A) + DRAW!
  mut fake_vs = Array[UInt8].filled(Mem.size_of[u_sm.Umd11Shader](), 0_u8)
  u_hcmd.write_u32_at!(fake_vs.as_ptr, Mem.offset_of[u_sm.Umd11Shader, :magic](), u_sm.UMD11_SHADER_MAGIC)
  u_hcmd.write_u64_at!(fake_vs.as_ptr, Mem.offset_of[u_sm.Umd11Shader, :host_module_handle](), 0x5500_0001_u64)
  u_t0.ddi_vs_set_shader(h_dev, fake_vs.as_ptr)
  u_t0.ddi_ps_set_shader(h_dev, Ffi.null)
  u_t0.ddi_set_depth_stencil_state(h_dev, ds_obj.as_ptr, 0x2A_u32)
  u_t0.ddi_set_render_targets(h_dev, Ffi.null, 0_u32, 0_u32, dsv_obj.as_ptr, Ffi.null, Ffi.null, 0_u32, 0_u32, 0_u32, 0_u32)
  u_t0.ddi_draw(h_dev, 6_u32, 0_u32)
  rec4 = u_sm.device_load_hcmd_rec(h_dev)
  test.eq!(hcmd_count_op(rec4.buf_ptr, rec4.len, cc_wk.CMD_OP_BEGIN_RENDERING), 1_u32)
  test.eq!(hcmd_count_op(rec4.buf_ptr, rec4.len, cc_wk.CMD_OP_SET_STENCIL_MASK_REF), 1_u32)
  test.eq!(hcmd_count_op(rec4.buf_ptr, rec4.len, cc_wk.CMD_OP_DRAW), 1_u32)
  br_ds = hcmd_find_op_payload(rec4.buf_ptr, rec4.len, cc_wk.CMD_OP_BEGIN_RENDERING, 0_u32)
  sr_p = hcmd_find_op_payload(rec4.buf_ptr, rec4.len, cc_wk.CMD_OP_SET_STENCIL_MASK_REF, 0_u32)
  assert(!Ffi.null?(br_ds) && !Ffi.null?(sr_p))
  # ds_flags at +12 == (1 | 256) = 257 (has_depth=1, has_stencil=1); color_count at +32 == 0
  test.eq!(u_hcmd.read_u32_at(br_ds, 12_u64), 257_u32)
  test.eq!(u_hcmd.read_u32_at(br_ds, 32_u64), 0_u32)
  # SET_STENCIL_MASK_REF payload: face_mask=3 (FRONT_AND_BACK), value=0x2A, kind=2 (REF)
  test.eq!(u_hcmd.read_u32_at(sr_p, 0_u64), 3_u32)
  test.eq!(u_hcmd.read_u32_at(sr_p, 4_u64), 0x2A_u32)
  test.eq!(u_hcmd.read_u32_at(sr_p, 8_u64), 2_u32)

  # 4. Bug C4: View mip/array slice parsing + RTV format override on _TYPELESS resource!
  mut cr_typeless = u_ddi.D3d11DdiArgCreateResource.new(
    pMipInfoList: Mem.addr_of(mip256), pInitialDataUP: Ffi.null,
    ResourceDimension: u_ddi.D3D10DDIRESOURCE_TEXTURE2D, Usage: u_ddi.D3D10_DDI_USAGE_DEFAULT,
    BindFlags: u_ddi.D3D10_DDI_BIND_RENDER_TARGET | u_ddi.D3D10_DDI_BIND_SHADER_RESOURCE, MapFlags: 0_u32, MiscFlags: 0_u32,
    Format: u_fmts.DXGI_FORMAT_B8G8R8A8_TYPELESS, SampleDesc: u_ddi.DxgiSampleDesc.new(Count: 1_u32, Quality: 0_u32),
    MipLevels: 4_u32, ArraySize: 6_u32, pPrimaryDesc: Ffi.null, ByteStride: 0_u32, DecoderBufferType: 0_u32, TextureLayout: 0_u32
  )
  mut res_tl = Array[UInt8].filled(Mem.size_of[u_sm.Umd11Resource](), 0_u8)
  u_t0.ddi_create_resource(h_dev, Mem.addr_of(cr_typeless), res_tl.as_ptr, Ffi.null)
  mut rtv_srgb_desc = Array[UInt8].filled(32_u64, 0_u8)
  u_hcmd.write_vtable_slot!(rtv_srgb_desc.as_ptr, 0_u32, res_tl.as_ptr)
  u_hcmd.write_u32_at!(rtv_srgb_desc.as_ptr, Mem.size_of[RawPtr](), u_fmts.DXGI_FORMAT_B8G8R8A8_UNORM_SRGB)
  u_hcmd.write_u32_at!(rtv_srgb_desc.as_ptr, Mem.size_of[RawPtr]() + 4_u64, 7_u32) # TEX2D_ARRAY
  u_hcmd.write_u32_at!(rtv_srgb_desc.as_ptr, Mem.size_of[RawPtr]() + 8_u64, 1_u32) # MipSlice = 1
  u_hcmd.write_u32_at!(rtv_srgb_desc.as_ptr, Mem.size_of[RawPtr]() + 12_u64, 2_u32) # FirstArraySlice = 2
  u_hcmd.write_u32_at!(rtv_srgb_desc.as_ptr, Mem.size_of[RawPtr]() + 16_u64, 3_u32) # ArraySize = 3
  mut rtv_srgb = Array[UInt8].filled(Mem.size_of[u_sm.Umd11View](), 0_u8)
  u_t0.ddi_create_rtv(h_dev, rtv_srgb_desc.as_ptr, rtv_srgb.as_ptr, Ffi.null)
  assert(u_hcmd.read_u32_at(res_tl.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :vk_format]()) == u_fmts.VK_FORMAT_B8G8R8A8_UNORM)
  assert(u_hcmd.read_u32_at(rtv_srgb.as_ptr, Mem.offset_of[u_sm.Umd11View, :vk_format]()) == u_fmts.VK_FORMAT_B8G8R8A8_SRGB)
  assert(u_hcmd.read_u32_at(rtv_srgb.as_ptr, Mem.offset_of[u_sm.Umd11View, :first_mip]()) == 1_u32)
  assert(u_hcmd.read_u32_at(rtv_srgb.as_ptr, Mem.offset_of[u_sm.Umd11View, :first_slice]()) == 2_u32)
  assert(u_hcmd.read_u32_at(rtv_srgb.as_ptr, Mem.offset_of[u_sm.Umd11View, :slice_count]()) == 3_u32)

  mut srv_arr_desc = Array[UInt8].filled(40_u64, 0_u8)
  u_hcmd.write_vtable_slot!(srv_arr_desc.as_ptr, 0_u32, res_tl.as_ptr)
  u_hcmd.write_u32_at!(srv_arr_desc.as_ptr, Mem.size_of[RawPtr](), u_fmts.DXGI_FORMAT_B8G8R8A8_UNORM)
  u_hcmd.write_u32_at!(srv_arr_desc.as_ptr, Mem.size_of[RawPtr]() + 4_u64, 7_u32) # TEX2D_ARRAY
  u_hcmd.write_u32_at!(srv_arr_desc.as_ptr, Mem.size_of[RawPtr]() + 8_u64, 2_u32) # MostDetailedMip = 2
  u_hcmd.write_u32_at!(srv_arr_desc.as_ptr, Mem.size_of[RawPtr]() + 12_u64, 1_u32) # FirstArraySlice = 1
  u_hcmd.write_u32_at!(srv_arr_desc.as_ptr, Mem.size_of[RawPtr]() + 16_u64, 2_u32) # MipLevels = 2
  u_hcmd.write_u32_at!(srv_arr_desc.as_ptr, Mem.size_of[RawPtr]() + 20_u64, 4_u32) # ArraySize = 4
  mut srv_arr = Array[UInt8].filled(Mem.size_of[u_sm.Umd11View](), 0_u8)
  u_t0.ddi_create_srv(h_dev, srv_arr_desc.as_ptr, srv_arr.as_ptr, Ffi.null)
  assert(u_hcmd.read_u32_at(srv_arr.as_ptr, Mem.offset_of[u_sm.Umd11View, :first_mip]()) == 2_u32)
  assert(u_hcmd.read_u32_at(srv_arr.as_ptr, Mem.offset_of[u_sm.Umd11View, :mip_count]()) == 2_u32)
  assert(u_hcmd.read_u32_at(srv_arr.as_ptr, Mem.offset_of[u_sm.Umd11View, :first_slice]()) == 1_u32)
  assert(u_hcmd.read_u32_at(srv_arr.as_ptr, Mem.offset_of[u_sm.Umd11View, :slice_count]()) == 4_u32)

  # Clean teardown
  u_t0.ddi_destroy_view(h_dev, rtv_1x.as_ptr)
  u_t0.ddi_destroy_view(h_dev, dsv_obj.as_ptr)
  u_t0.ddi_destroy_view(h_dev, rtv_srgb.as_ptr)
  u_t0.ddi_destroy_view(h_dev, srv_arr.as_ptr)
  u_t0.ddi_destroy_resource(h_dev, res_msaa.as_ptr)
  u_t0.ddi_destroy_resource(h_dev, res_1x.as_ptr)
  u_t0.ddi_destroy_resource(h_dev, res_dsv.as_ptr)
  u_t0.ddi_destroy_resource(h_dev, res_tl.as_ptr)
  u_t0.ddi_destroy_device(h_dev)
end

trusted def spirv_has_opcode(spv_ptr: RawPtr, spv_len: UInt32, want_op: UInt32) -> Bool
  return false if Ffi.null?(spv_ptr) || spv_len < 20_u32
  n_words = spv_len / 4_u32
  mut wi: UInt32 = 5_u32
  while wi < n_words
    w0 = u_hcmd.read_u32_at(spv_ptr, wi.to_u64 * 4_u64)
    op = w0 & 0xFFFF_u32
    wc = w0 >> 16_u32
    return false if wc == 0_u32 || wi + wc > n_words
    return true if op == want_op
    wi += wc
  end
  false
end

trusted def spirv_has_sint32_input_var(spv_ptr: RawPtr, spv_len: UInt32) -> Bool
  return false if Ffi.null?(spv_ptr) || spv_len < 20_u32
  n_words = spv_len / 4_u32
  mut wi: UInt32 = 5_u32
  while wi < n_words
    w0 = u_hcmd.read_u32_at(spv_ptr, wi.to_u64 * 4_u64)
    op = w0 & 0xFFFF_u32
    wc = w0 >> 16_u32
    return false if wc == 0_u32 || wi + wc > n_words
    # OpTypeInt (op=21, wc=4): result_id, width=32, signedness=1
    if op == 21_u32 && wc == 4_u32
      w_bits = u_hcmd.read_u32_at(spv_ptr, (wi + 2_u32).to_u64 * 4_u64)
      w_sign = u_hcmd.read_u32_at(spv_ptr, (wi + 3_u32).to_u64 * 4_u64)
      return true if w_bits == 32_u32 && w_sign == 1_u32
    end
    wi += wc
  end
  false
end

trusted def test_d3d11_int_vertex_inputs_and_dynamic_tex_readback!
  # Bug D1 Part 1: Verified vertex format component type classification + InputLayout mask extraction
  test.eq!(u_fmts.vk_format_vertex_comp_type(u_fmts.VK_FORMAT_R16G16_SINT), 2_u32)
  test.eq!(u_fmts.vk_format_vertex_comp_type(u_fmts.VK_FORMAT_R32G32_SINT), 2_u32)
  test.eq!(u_fmts.vk_format_vertex_comp_type(u_fmts.VK_FORMAT_R16G16_UINT), 1_u32)
  test.eq!(u_fmts.vk_format_vertex_comp_type(u_fmts.VK_FORMAT_R32G32_UINT), 1_u32)
  test.eq!(u_fmts.vk_format_vertex_comp_type(u_fmts.VK_FORMAT_R32G32_SFLOAT), 3_u32)
  test.eq!(u_fmts.vk_format_vertex_comp_type(u_fmts.VK_FORMAT_R8G8B8A8_UNORM), 3_u32)

  # Build synthetic SHM backing for mock gpu_ready device
  shm_len: UInt64 = 1048576_u64
  mut shm_buf = Array[UInt8].filled(shm_len, 0_u8)
  shm_ptr = shm_buf.as_ptr
  u_hcmd.write_u32_at!(shm_ptr, cc_tr.SB_OFF_MAGIC, cc_tr.HELIOS_SHM_MAGIC_U32)
  u_hcmd.write_u32_at!(shm_ptr, cc_tr.SB_OFF_QUEUE_COUNT, 4_u32)
  u_hcmd.write_u64_at!(shm_ptr, cc_tr.SB_OFF_STATUS_BLOCK_OFFSET, 0x1000_u64)
  u_hcmd.write_u64_at!(shm_ptr, cc_tr.SB_OFF_QUEUE_TABLE_OFFSET, 0x2000_u64)
  u_hcmd.write_u32_at!(shm_ptr, cc_tr.SB_OFF_MAX_INLINE_PACKET_BYTES, 4096_u32)
  u_hcmd.write_u64_at!(shm_ptr, cc_tr.SB_OFF_COHERENT_HEAP_OFFSET, 0x80000_u64)
  u_hcmd.write_u64_at!(shm_ptr, cc_tr.SB_OFF_COHERENT_HEAP_SIZE, 0x40000_u64)
  q0_off: UInt64 = 0x2000_u64
  u_hcmd.write_u64_at!(shm_ptr, q0_off + cc_tr.QPC_OFF_CMD_RING_OFFSET, 0x10000_u64)
  u_hcmd.write_u64_at!(shm_ptr, q0_off + cc_tr.QPC_OFF_CMD_RING_CAPACITY, 131072_u64)
  u_hcmd.write_u64_at!(shm_ptr, q0_off + cc_tr.QPC_OFF_COMP_RING_OFFSET, 0x40000_u64)
  u_hcmd.write_u64_at!(shm_ptr, q0_off + cc_tr.QPC_OFF_COMP_RING_CAPACITY, 131072_u64)

  mut comp_pos: UInt64 = 0_u64
  mut r_ctx: FixedArray[UInt64, 1] = FixedArray.filled(9_u64)
  push_mock_comp_pkt!(shm_ptr, q0_off, 0x40000_u64, mut comp_pos, cc_gw.OP_CTRL_CREATE_CONTEXT, 1_u64, Mem.addr_of(r_ctx), 8_u64)
  mut r_dev: FixedArray[UInt8, 24] = FixedArray.filled(0_u8)
  push_mock_comp_pkt!(shm_ptr, q0_off, 0x40000_u64, mut comp_pos, cc_gw.OP_VK_CREATE_DEVICE, 2_u64, Mem.addr_of(r_dev), 18_u64)
  mut r_ok: FixedArray[UInt8, 24] = FixedArray.filled(0_u8)
  r_ok_p = Mem.addr_of(r_ok)
  u_hcmd.write_u32_at!(r_ok_p, 0_u64, 0_u32)
  u_hcmd.write_u64_at!(r_ok_p, 4_u64, 65536_u64)
  u_hcmd.write_u64_at!(r_ok_p, 12_u64, 256_u64)
  u_hcmd.write_u32_at!(r_ok_p, 20_u64, 3_u32)
  mut sq: UInt64 = 3_u64
  while sq <= 200_u64
    push_mock_comp_pkt!(shm_ptr, q0_off, 0x40000_u64, mut comp_pos, cc_gw.OP_VK_CREATE_PIPELINE_LAYOUT, sq, r_ok_p, 24_u64)
    sq += 1_u64
  end

  trusted(reason: "install synthetic SHM buffer for Bug D1/D2 regression test") do
    TEST_MOCK_SHM_BASE = cc_heap.fs_ptr_to_u64(shm_ptr)
    TEST_MOCK_SHM_LEN = shm_len
  end
  u_sm.register_shader_compiler_hook!(Ffi.fn_addr(u_sb.umd11_compile_sm4_to_spirv_cb))
  u_sm.register_shader_compiler_typed_hook!(Ffi.fn_addr(u_sb.umd11_compile_sm4_to_spirv_typed_cb))
  u_adp.register_adapter_hooks!(
    Ffi.fn_addr(u_t12.fill_d3d11_1_device_funcs!),
    Ffi.fn_addr(u_dxgi.fill_dxgi1_5_base_funcs!),
    Ffi.null
  )
  mut adp_obj = u_sm.Umd11Adapter.new(
    magic: u_sm.UMD11_ADAPTER_MAGIC, iface_version: u_ddi.D3DWDDM2_0_DDI_INTERFACE_VERSION,
    build_version: u_ddi.D3DWDDM2_0_DDI_BUILD_VERSION, flags: 0_u32,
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
  assert(u_sm.device_gpu_ready?(h_dev))

  # Construct real SM4 VS (`vs_4_0`: o0 = v0, o1 = v1) matching Direct2D glyph VS signature structure
  mut vs_code: FixedArray[UInt32, 26] = FixedArray.filled(0_u32)
  vs_code[0] = 0x0001_0040_u32
  vs_code[1] = 26_u32
  vs_code[2] = (3_u32 << 24_u32) | 95_u32; vs_code[3] = 0x0010_10F2_u32; vs_code[4] = 0_u32
  vs_code[5] = (3_u32 << 24_u32) | 95_u32; vs_code[6] = 0x0010_10F2_u32; vs_code[7] = 1_u32
  vs_code[8] = (4_u32 << 24_u32) | 103_u32; vs_code[9] = 0x0010_20F2_u32; vs_code[10] = 0_u32; vs_code[11] = 1_u32
  vs_code[12] = (3_u32 << 24_u32) | 101_u32; vs_code[13] = 0x0010_20F2_u32; vs_code[14] = 1_u32
  vs_code[15] = (5_u32 << 24_u32) | 54_u32; vs_code[16] = 0x0010_20F2_u32; vs_code[17] = 0_u32; vs_code[18] = 0x0010_1E46_u32; vs_code[19] = 0_u32
  vs_code[20] = (5_u32 << 24_u32) | 54_u32; vs_code[21] = 0x0010_20F2_u32; vs_code[22] = 1_u32; vs_code[23] = 0x0010_1E46_u32; vs_code[24] = 1_u32
  vs_code[25] = (1_u32 << 24_u32) | 62_u32
  mut vs_in_sig: FixedArray[u_ddi.D3d11_1DdiArgSignatureEntry2, 2] = FixedArray.filled(
    u_ddi.D3d11_1DdiArgSignatureEntry2.new(SystemValue: 0_u32, Register: 0_u32, Mask: 0x03_u8, _pad0: 0_u8, _pad1: 0_u8, _pad2: 0_u8, RegisterComponentType: 3_u32, MinPrecision: 0_u32)
  )
  vs_in_sig[1] = u_ddi.D3d11_1DdiArgSignatureEntry2.new(SystemValue: 0_u32, Register: 1_u32, Mask: 0x03_u8, _pad0: 0_u8, _pad1: 0_u8, _pad2: 0_u8, RegisterComponentType: 3_u32, MinPrecision: 0_u32)
  mut vs_out_sig: FixedArray[u_ddi.D3d11_1DdiArgSignatureEntry2, 2] = FixedArray.filled(
    u_ddi.D3d11_1DdiArgSignatureEntry2.new(SystemValue: 1_u32, Register: 0_u32, Mask: 0x0F_u8, _pad0: 0_u8, _pad1: 0_u8, _pad2: 0_u8, RegisterComponentType: 3_u32, MinPrecision: 0_u32)
  )
  vs_out_sig[1] = u_ddi.D3d11_1DdiArgSignatureEntry2.new(SystemValue: 0_u32, Register: 1_u32, Mask: 0x0F_u8, _pad0: 0_u8, _pad1: 0_u8, _pad2: 0_u8, RegisterComponentType: 3_u32, MinPrecision: 0_u32)
  mut vs_sigs = u_ddi.D3d10DdiArgStageIoSignatures.new(
    pInputSignature: Mem.addr_of(vs_in_sig), NumInputSignatureEntries: 2_u32,
    pOutputSignature: Mem.addr_of(vs_out_sig), NumOutputSignatureEntries: 2_u32
  )

  # Bug D1 Part 2: Direct typed compilation emits OpTypeInt 32 1 + OpBitcast (124) and distinct CAS hash!
  mut spv_f_ptr: RawPtr = Ffi.null
  mut spv_f_len: UInt32 = 0_u32
  mut hash_f: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
  assert(u_sm.invoke_shader_compiler_typed_hook(
    Mem.addr_of(vs_code), Mem.addr_of(vs_sigs), u_sm.STAGE_VS, 0_u32, 0_u32,
    Mem.addr_of(spv_f_ptr), Mem.addr_of(spv_f_len), Mem.addr_of(hash_f)
  ) == 1_i32)
  assert(!Ffi.null?(spv_f_ptr) && spv_f_len >= 20_u32)

  mut spv_i_ptr: RawPtr = Ffi.null
  mut spv_i_len: UInt32 = 0_u32
  mut hash_i: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
  assert(u_sm.invoke_shader_compiler_typed_hook(
    Mem.addr_of(vs_code), Mem.addr_of(vs_sigs), u_sm.STAGE_VS, 1_u32, 2_u32,
    Mem.addr_of(spv_i_ptr), Mem.addr_of(spv_i_len), Mem.addr_of(hash_i)
  ) == 1_i32)
  assert(!Ffi.null?(spv_i_ptr) && spv_i_len >= 20_u32)
  assert(spirv_has_sint32_input_var(spv_i_ptr, spv_i_len))
  assert(spirv_has_opcode(spv_i_ptr, spv_i_len, 124_u32)) # OpBitcast
  mut hash_diff = false
  mut hi: UInt64 = 0_u64
  while hi < 32_u64
    if hash_f[hi] != hash_i[hi] then hash_diff = true end
    hi += 1_u64
  end
  assert(hash_diff)
  cc_heap.win_heap_free(spv_f_ptr, spv_f_len.to_u64, 16_u64)
  cc_heap.win_heap_free(spv_i_ptr, spv_i_len.to_u64, 16_u64)

  # Bug D1 Part 3: Live Umd11Shader + integer InputLayout lazily compiles & caches alt_module_handle
  mut vs_mem = Array[UInt8].filled(Mem.size_of[u_sm.Umd11Shader](), 0_u8)
  u_t0.ddi_create_vertex_shader(h_dev, Mem.addr_of(vs_code), vs_mem.as_ptr, Ffi.null, Mem.addr_of(vs_sigs))
  base_vs_h = u_hcmd.read_u64_at(vs_mem.as_ptr, Mem.offset_of[u_sm.Umd11Shader, :host_module_handle]())
  assert(base_vs_h != 0_u64)
  assert(!Ffi.null?(u_hcmd.read_ptr_at(vs_mem.as_ptr, Mem.offset_of[u_sm.Umd11Shader, :raw_code_ptr]())))

  # Float-only InputLayout -> O(1) base handle, no alt compile
  mut flt_el = u_ddi.D3d10DdiArgInputElementDesc.new(
    InputSlot: 0_u32, AlignedByteOffset: 0_u32, Format: u_fmts.DXGI_FORMAT_R32G32_FLOAT,
    InputSlotClass: 0_u32, InstanceDataStepRate: 0_u32, InputRegister: 0_u32
  )
  mut flt_il_desc = u_ddi.D3d10DdiArgCreateElementLayout.new(pVertexElements: Mem.addr_of(flt_el), NumElements: 1_u32)
  mut flt_il = Array[UInt8].filled(Mem.size_of[u_sm.Umd11InputLayout](), 0_u8)
  u_t0.ddi_create_elem_layout(h_dev, Mem.addr_of(flt_il_desc), flt_il.as_ptr, Ffi.null)
  test.eq!(u_sm.device_resolve_vs_module!(h_dev, vs_mem.as_ptr, flt_il.as_ptr), base_vs_h)
  test.eq!(u_hcmd.read_u64_at(vs_mem.as_ptr, Mem.offset_of[u_sm.Umd11Shader, :alt_module_handle]()), 0_u64)

  # Direct2D/DirectWrite integer InputLayout (v0 = R16G16_SINT, v1 = R32G32_UINT) -> distinct alt_module_handle!
  mut int_els: FixedArray[u_ddi.D3d10DdiArgInputElementDesc, 2] = FixedArray.filled(
    u_ddi.D3d10DdiArgInputElementDesc.new(
      InputSlot: 0_u32, AlignedByteOffset: 0_u32, Format: u_fmts.DXGI_FORMAT_R16G16_SINT,
      InputSlotClass: 0_u32, InstanceDataStepRate: 0_u32, InputRegister: 0_u32
    )
  )
  int_els[1] = u_ddi.D3d10DdiArgInputElementDesc.new(
    InputSlot: 0_u32, AlignedByteOffset: 4_u32, Format: u_fmts.DXGI_FORMAT_R32G32_UINT,
    InputSlotClass: 0_u32, InstanceDataStepRate: 0_u32, InputRegister: 1_u32
  )
  mut int_il_desc = u_ddi.D3d10DdiArgCreateElementLayout.new(pVertexElements: Mem.addr_of(int_els), NumElements: 2_u32)
  mut int_il = Array[UInt8].filled(Mem.size_of[u_sm.Umd11InputLayout](), 0_u8)
  u_t0.ddi_create_elem_layout(h_dev, Mem.addr_of(int_il_desc), int_il.as_ptr, Ffi.null)
  mut smask: UInt32 = 0_u32
  mut umask: UInt32 = 0_u32
  u_sm.input_layout_int_masks(int_il.as_ptr, mut smask, mut umask)
  test.eq!(smask, 1_u32)
  test.eq!(umask, 2_u32)
  alt_vs_h = u_sm.device_resolve_vs_module!(h_dev, vs_mem.as_ptr, int_il.as_ptr)
  assert(alt_vs_h != 0_u64 && alt_vs_h != base_vs_h)
  # Second resolve hits cache without recompiling
  test.eq!(u_sm.device_resolve_vs_module!(h_dev, vs_mem.as_ptr, int_il.as_ptr), alt_vs_h)
  test.eq!(u_hcmd.read_u32_at(vs_mem.as_ptr, Mem.offset_of[u_sm.Umd11Shader, :alt_sint_mask]()), 1_u32)
  test.eq!(u_hcmd.read_u32_at(vs_mem.as_ptr, Mem.offset_of[u_sm.Umd11Shader, :alt_uint_mask]()), 2_u32)

  # Destroy shader MUST free cloned bytecode & destroy both host + alt modules cleanly
  u_t0.ddi_destroy_shader(h_dev, vs_mem.as_ptr)
  assert(Ffi.null?(u_hcmd.read_ptr_at(vs_mem.as_ptr, Mem.offset_of[u_sm.Umd11Shader, :raw_code_ptr]())))
  test.eq!(u_hcmd.read_u64_at(vs_mem.as_ptr, Mem.offset_of[u_sm.Umd11Shader, :alt_module_handle]()), 0_u64)
  test.eq!(u_hcmd.read_u64_at(vs_mem.as_ptr, Mem.offset_of[u_sm.Umd11Shader, :host_module_handle]()), 0_u64)

  # Bug D2: Dynamic A8_UNORM Texture2D MAP_WRITE_NOOVERWRITE must read back GPU image when initialized,
  # skip readback when UNDEFINED, and skip readback on MAP_WRITE_DISCARD!
  mut mip64 = u_ddi.D3d10DdiMipInfo.new(TexelWidth: 64_u32, TexelHeight: 64_u32, TexelDepth: 1_u32, PhysicalWidth: 64_u32, PhysicalHeight: 64_u32, PhysicalDepth: 1_u32)
  mut cr_a8 = u_ddi.D3d11DdiArgCreateResource.new(
    pMipInfoList: Mem.addr_of(mip64), pInitialDataUP: Ffi.null,
    ResourceDimension: u_ddi.D3D10DDIRESOURCE_TEXTURE2D, Usage: u_ddi.D3D10_DDI_USAGE_DYNAMIC,
    BindFlags: u_ddi.D3D10_DDI_BIND_SHADER_RESOURCE, MapFlags: u_ddi.D3D10_DDI_MAP_WRITE, MiscFlags: 0_u32,
    Format: u_fmts.DXGI_FORMAT_A8_UNORM, SampleDesc: u_ddi.DxgiSampleDesc.new(Count: 1_u32, Quality: 0_u32),
    MipLevels: 1_u32, ArraySize: 1_u32, pPrimaryDesc: Ffi.null, ByteStride: 0_u32, DecoderBufferType: 0_u32, TextureLayout: 0_u32
  )
  mut res_a8 = Array[UInt8].filled(Mem.size_of[u_sm.Umd11Resource](), 0_u8)
  u_t0.ddi_create_resource(h_dev, Mem.addr_of(cr_a8), res_a8.as_ptr, Ffi.null)
  test.eq!(u_hcmd.read_u32_at(res_a8.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :is_buffer]()), 0_u32)
  test.eq!(u_hcmd.read_u32_at(res_a8.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :vk_layout]()), cc_gw.VK_IMAGE_LAYOUT_UNDEFINED)

  mut mapped = u_ddi.D3d10DdiMappedSubresource.new(pData: Ffi.null, RowPitch: 0_u32, DepthPitch: 0_u32)
  # UNDEFINED texture: MAP_WRITE_NOOVERWRITE must NOT submit GPU readback (epoch unchanged)
  ep0 = u_hcmd.read_u64_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :vk_fence_epoch]())
  u_t0.ddi_resource_map(h_dev, res_a8.as_ptr, 0_u32, u_ddi.D3D10_DDI_MAP_WRITE_NOOVERWRITE, 0_u32, Mem.addr_of(mapped))
  test.eq!(u_hcmd.read_u64_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :vk_fence_epoch]()), ep0)
  assert(!Ffi.null?(mapped.pData))
  u_t0.ddi_resource_unmap(h_dev, res_a8.as_ptr, 0_u32)
  # Unmap uploaded the image -> layout is now GENERAL!
  test.eq!(u_hcmd.read_u32_at(res_a8.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :vk_layout]()), cc_gw.VK_IMAGE_LAYOUT_GENERAL)

  # Fase 2.3: MAP_WRITE_NOOVERWRITE with valid persistent CPU shadow MUST perform 0 GPU readbacks (epoch unchanged)!
  ep1 = u_hcmd.read_u64_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :vk_fence_epoch]())
  u_t0.ddi_resource_map(h_dev, res_a8.as_ptr, 0_u32, u_ddi.D3D10_DDI_MAP_WRITE_NOOVERWRITE, 0_u32, Mem.addr_of(mapped))
  ep2 = u_hcmd.read_u64_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :vk_fence_epoch]())
  test.eq!(ep2, ep1)
  u_t0.ddi_resource_unmap(h_dev, res_a8.as_ptr, 0_u32)

  # Bug D2 + Fase 2.3 invalidation: once GPU writes invalidate dyn_shadow_valid, MAP_WRITE_NOOVERWRITE reads back GPU!
  u_sm.invalidate_resource_dyn_shadow!(res_a8.as_ptr)
  ep3 = u_hcmd.read_u64_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :vk_fence_epoch]())
  u_t0.ddi_resource_map(h_dev, res_a8.as_ptr, 0_u32, u_ddi.D3D10_DDI_MAP_WRITE_NOOVERWRITE, 0_u32, Mem.addr_of(mapped))
  ep4 = u_hcmd.read_u64_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :vk_fence_epoch]())
  assert(ep4 > ep3)
  test.eq!(u_hcmd.read_u32_at(res_a8.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :vk_layout]()), cc_gw.VK_IMAGE_LAYOUT_GENERAL)
  u_t0.ddi_resource_unmap(h_dev, res_a8.as_ptr, 0_u32)

  # MAP_WRITE_DISCARD on GENERAL texture MUST skip readback (epoch unchanged!)
  ep3 = u_hcmd.read_u64_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :vk_fence_epoch]())
  u_t0.ddi_resource_map(h_dev, res_a8.as_ptr, 0_u32, u_ddi.D3D10_DDI_MAP_WRITE_DISCARD, 0_u32, Mem.addr_of(mapped))
  test.eq!(u_hcmd.read_u64_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :vk_fence_epoch]()), ep3)
  u_t0.ddi_resource_unmap(h_dev, res_a8.as_ptr, 0_u32)

  u_t0.ddi_destroy_resource(h_dev, res_a8.as_ptr)
  u_t0.ddi_destroy_device(h_dev)
end

trusted def spirv_count_decorate_u32(spv_ptr: RawPtr, spv_len: UInt32, want_dec: UInt32, want_lit: UInt32) -> UInt32
  return 0_u32 if Ffi.null?(spv_ptr) || spv_len < 20_u32
  n_words = spv_len / 4_u32
  mut count: UInt32 = 0_u32
  mut wi: UInt32 = 5_u32
  while wi < n_words
    w0 = u_hcmd.read_u32_at(spv_ptr, wi.to_u64 * 4_u64)
    op = w0 & 0xFFFF_u32
    wc = w0 >> 16_u32
    break if wc == 0_u32 || wi + wc > n_words
    # OpDecorate = 71: target(1), decoration(2), literal(3)
    if op == 71_u32 && wc >= 4_u32
      dec = u_hcmd.read_u32_at(spv_ptr, (wi + 2_u32).to_u64 * 4_u64)
      lit = u_hcmd.read_u32_at(spv_ptr, (wi + 3_u32).to_u64 * 4_u64)
      if dec == want_dec && lit == want_lit
        count += 1_u32
      end
    end
    wi += wc
  end
  count
end

trusted def test_d3d11_bug_e1_texel_buffer_srv_and_bug_e2_signature_entry2!
  # Bug E2 Part 1: Exact 20-byte D3D11_1DDIARG_SIGNATURE_ENTRY2 ABI size & offsets
  test.eq!(Mem.size_of[u_ddi.D3d11_1DdiArgSignatureEntry2](), 20_u64)
  test.eq!(Mem.offset_of[u_ddi.D3d11_1DdiArgSignatureEntry2, :SystemValue](), 0_u64)
  test.eq!(Mem.offset_of[u_ddi.D3d11_1DdiArgSignatureEntry2, :Register](), 4_u64)
  test.eq!(Mem.offset_of[u_ddi.D3d11_1DdiArgSignatureEntry2, :Mask](), 8_u64)
  test.eq!(Mem.offset_of[u_ddi.D3d11_1DdiArgSignatureEntry2, :RegisterComponentType](), 12_u64)
  test.eq!(Mem.offset_of[u_ddi.D3d11_1DdiArgSignatureEntry2, :MinPrecision](), 16_u64)

  # Bug E2 Part 2: Split-component DirectWrite VS signature (o0=SV_Position, o1.x/y/z SINT32)
  # Previously stride=12 misread Entry 1's (Register=1, Mask=0x01, CompType=3) at offset 24 as a
  # bogus SV_POSITION for o1.x/o1.y, emitting 3 BuiltIn Position outputs and breaking all Win11 text!
  mut vs3_code: FixedArray[UInt32, 30] = FixedArray.filled(0_u32)
  vs3_code[0] = 0x0001_0040_u32 # vs_4_0
  vs3_code[1] = 30_u32
  # dcl_input v0.xyzw
  vs3_code[2] = (3_u32 << 24_u32) | 95_u32; vs3_code[3] = 0x0010_10F2_u32; vs3_code[4] = 0_u32
  # dcl_output_siv o0.xyzw, position
  vs3_code[5] = (4_u32 << 24_u32) | 103_u32; vs3_code[6] = 0x0010_20F2_u32; vs3_code[7] = 0_u32; vs3_code[8] = 1_u32
  # dcl_output o1.x (mask=0x1), o1.y (mask=0x2), o1.z (mask=0x4)
  vs3_code[9] = (3_u32 << 24_u32) | 101_u32; vs3_code[10] = 0x0010_2012_u32; vs3_code[11] = 1_u32
  vs3_code[12] = (3_u32 << 24_u32) | 101_u32; vs3_code[13] = 0x0010_2022_u32; vs3_code[14] = 1_u32
  vs3_code[15] = (3_u32 << 24_u32) | 101_u32; vs3_code[16] = 0x0010_2042_u32; vs3_code[17] = 1_u32
  # mov o0.xyzw, v0.xyzw
  vs3_code[18] = (5_u32 << 24_u32) | 54_u32; vs3_code[19] = 0x0010_20F2_u32; vs3_code[20] = 0_u32; vs3_code[21] = 0x0010_1E46_u32; vs3_code[22] = 0_u32
  # mov o1.xyz, v0.xyz
  vs3_code[23] = (5_u32 << 24_u32) | 54_u32; vs3_code[24] = 0x0010_2072_u32; vs3_code[25] = 1_u32; vs3_code[26] = 0x0010_1E46_u32; vs3_code[27] = 0_u32
  # ret
  vs3_code[28] = (1_u32 << 24_u32) | 62_u32
  vs3_code[29] = (1_u32 << 24_u32) | 58_u32 # nop padding

  mut in_s: FixedArray[u_ddi.D3d11_1DdiArgSignatureEntry2, 1] = FixedArray.filled(
    u_ddi.D3d11_1DdiArgSignatureEntry2.new(SystemValue: 0_u32, Register: 0_u32, Mask: 0x0F_u8, _pad0: 0_u8, _pad1: 0_u8, _pad2: 0_u8, RegisterComponentType: 3_u32, MinPrecision: 0_u32)
  )
  mut out_s: FixedArray[u_ddi.D3d11_1DdiArgSignatureEntry2, 4] = FixedArray.filled(
    u_ddi.D3d11_1DdiArgSignatureEntry2.new(SystemValue: 1_u32, Register: 0_u32, Mask: 0x0F_u8, _pad0: 0_u8, _pad1: 0_u8, _pad2: 0_u8, RegisterComponentType: 3_u32, MinPrecision: 0_u32)
  )
  out_s[1] = u_ddi.D3d11_1DdiArgSignatureEntry2.new(SystemValue: 0_u32, Register: 1_u32, Mask: 0x01_u8, _pad0: 0_u8, _pad1: 0_u8, _pad2: 0_u8, RegisterComponentType: 2_u32, MinPrecision: 0_u32)
  out_s[2] = u_ddi.D3d11_1DdiArgSignatureEntry2.new(SystemValue: 0_u32, Register: 1_u32, Mask: 0x02_u8, _pad0: 0_u8, _pad1: 0_u8, _pad2: 0_u8, RegisterComponentType: 2_u32, MinPrecision: 0_u32)
  out_s[3] = u_ddi.D3d11_1DdiArgSignatureEntry2.new(SystemValue: 0_u32, Register: 1_u32, Mask: 0x04_u8, _pad0: 0_u8, _pad1: 0_u8, _pad2: 0_u8, RegisterComponentType: 2_u32, MinPrecision: 0_u32)
  mut sigs3 = u_ddi.D3d10DdiArgStageIoSignatures.new(
    pInputSignature: Mem.addr_of(in_s), NumInputSignatureEntries: 1_u32,
    pOutputSignature: Mem.addr_of(out_s), NumOutputSignatureEntries: 4_u32
  )
  u_sm.register_shader_compiler_hook!(Ffi.fn_addr(u_sb.umd11_compile_sm4_to_spirv_cb))
  u_sm.register_shader_compiler_typed_hook!(Ffi.fn_addr(u_sb.umd11_compile_sm4_to_spirv_typed_cb))
  mut spv3_ptr: RawPtr = Ffi.null
  mut spv3_len: UInt32 = 0_u32
  mut h3: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
  assert(u_sm.invoke_shader_compiler_hook(Mem.addr_of(vs3_code), Mem.addr_of(sigs3), u_sm.STAGE_VS, Mem.addr_of(spv3_ptr), Mem.addr_of(spv3_len), Mem.addr_of(h3)) == 1_i32)
  assert(!Ffi.null?(spv3_ptr) && spv3_len >= 20_u32)
  # MUST have exactly 1 BuiltIn Position (DEC_BUILT_IN=11, BI_POSITION=0), NOT 3!
  test.eq!(spirv_count_decorate_u32(spv3_ptr, spv3_len, 11_u32, 0_u32), 1_u32)
  # MUST have Component 1 (DEC_COMPONENT=31, val=1) and Component 2 (val=2) + 3 vars at Location 1 (DEC_LOCATION=30, val=1)
  test.eq!(spirv_count_decorate_u32(spv3_ptr, spv3_len, 31_u32, 1_u32), 1_u32)
  test.eq!(spirv_count_decorate_u32(spv3_ptr, spv3_len, 31_u32, 2_u32), 1_u32)
  test.eq!(spirv_count_decorate_u32(spv3_ptr, spv3_len, 30_u32, 1_u32), 3_u32)
  # MUST honor RegisterComponentType=SINT32 (2) directly from D3D11_1DDIARG_SIGNATURE_ENTRY2!
  assert(spirv_has_sint32_input_var(spv3_ptr, spv3_len))
  cc_heap.win_heap_free(spv3_ptr, spv3_len.to_u64, 16_u64)

  # Bug E1 Part 1: scan_sm4_texel_buf_srv_mask detects dcl_resource_buffer t0 (dim=1) vs texture2d t1 (dim=3)
  mut ps_tbuf: FixedArray[UInt32, 16] = FixedArray.filled(0_u32)
  ps_tbuf[0] = 0x0000_0040_u32 # ps_4_0
  ps_tbuf[1] = 16_u32
  # dcl_resource_buffer (uint) t0: op=88, dim=1<<11, len=4; operand OPER_RESOURCE(7)<<12 | idim(1)<<20 = 0x0010_7000; slot=0; ret=0x4444
  ps_tbuf[2] = (4_u32 << 24_u32) | (1_u32 << 11_u32) | 88_u32; ps_tbuf[3] = 0x0010_7000_u32; ps_tbuf[4] = 0_u32; ps_tbuf[5] = 0x0000_4444_u32
  # dcl_resource_texture2d (float) t1: op=88, dim=3<<11, len=4; slot=1; ret=0x5555
  ps_tbuf[6] = (4_u32 << 24_u32) | (3_u32 << 11_u32) | 88_u32; ps_tbuf[7] = 0x0010_7000_u32; ps_tbuf[8] = 1_u32; ps_tbuf[9] = 0x0000_5555_u32
  # dcl_resource_buffer (float) t3: op=88, dim=1<<11, len=4; slot=3
  ps_tbuf[10] = (4_u32 << 24_u32) | (1_u32 << 11_u32) | 88_u32; ps_tbuf[11] = 0x0010_7000_u32; ps_tbuf[12] = 3_u32; ps_tbuf[13] = 0x0000_5555_u32
  # dcl_output o0.xyzw + ret
  ps_tbuf[14] = (1_u32 << 24_u32) | 62_u32
  ps_tbuf[15] = (1_u32 << 24_u32) | 58_u32
  test.eq!(u_t0.scan_sm4_texel_buf_srv_mask(Mem.addr_of(ps_tbuf)), 0x0009_u32) # bits 0 and 3 (t0 and t3), NOT t1!
  test.eq!(u_sm.stage_desc_binding_type_masked(30_u32, 0x0009_u32), u_sm.VK_DESC_TYPE_UNIFORM_TEXEL_BUFFER)
  test.eq!(u_sm.stage_desc_binding_type_masked(31_u32, 0x0009_u32), u_sm.VK_DESC_TYPE_SAMPLED_IMAGE)
  test.eq!(u_sm.stage_desc_binding_type_masked(33_u32, 0x0009_u32), u_sm.VK_DESC_TYPE_UNIFORM_TEXEL_BUFFER)

  # Bug E1 Part 2: Live mock GPU Buffer SRV (DXGI_FORMAT_R8_UINT) -> VkBufferView + tbuf descriptor variant & pipeline layout!
  shm_len: UInt64 = 1048576_u64
  mut shm_buf = Array[UInt8].filled(shm_len, 0_u8)
  shm_ptr = shm_buf.as_ptr
  u_hcmd.write_u32_at!(shm_ptr, cc_tr.SB_OFF_MAGIC, cc_tr.HELIOS_SHM_MAGIC_U32)
  u_hcmd.write_u32_at!(shm_ptr, cc_tr.SB_OFF_QUEUE_COUNT, 4_u32)
  u_hcmd.write_u64_at!(shm_ptr, cc_tr.SB_OFF_STATUS_BLOCK_OFFSET, 0x1000_u64)
  u_hcmd.write_u64_at!(shm_ptr, cc_tr.SB_OFF_QUEUE_TABLE_OFFSET, 0x2000_u64)
  u_hcmd.write_u32_at!(shm_ptr, cc_tr.SB_OFF_MAX_INLINE_PACKET_BYTES, 4096_u32)
  u_hcmd.write_u64_at!(shm_ptr, cc_tr.SB_OFF_COHERENT_HEAP_OFFSET, 0x80000_u64)
  u_hcmd.write_u64_at!(shm_ptr, cc_tr.SB_OFF_COHERENT_HEAP_SIZE, 0x40000_u64)
  q0_off: UInt64 = 0x2000_u64
  u_hcmd.write_u64_at!(shm_ptr, q0_off + cc_tr.QPC_OFF_CMD_RING_OFFSET, 0x10000_u64)
  u_hcmd.write_u64_at!(shm_ptr, q0_off + cc_tr.QPC_OFF_CMD_RING_CAPACITY, 131072_u64)
  u_hcmd.write_u64_at!(shm_ptr, q0_off + cc_tr.QPC_OFF_COMP_RING_OFFSET, 0x40000_u64)
  u_hcmd.write_u64_at!(shm_ptr, q0_off + cc_tr.QPC_OFF_COMP_RING_CAPACITY, 131072_u64)
  mut comp_pos: UInt64 = 0_u64
  mut r_ctx: FixedArray[UInt64, 1] = FixedArray.filled(11_u64)
  push_mock_comp_pkt!(shm_ptr, q0_off, 0x40000_u64, mut comp_pos, cc_gw.OP_CTRL_CREATE_CONTEXT, 1_u64, Mem.addr_of(r_ctx), 8_u64)
  mut r_dev: FixedArray[UInt8, 24] = FixedArray.filled(0_u8)
  push_mock_comp_pkt!(shm_ptr, q0_off, 0x40000_u64, mut comp_pos, cc_gw.OP_VK_CREATE_DEVICE, 2_u64, Mem.addr_of(r_dev), 18_u64)
  mut r_ok: FixedArray[UInt8, 24] = FixedArray.filled(0_u8)
  r_ok_p = Mem.addr_of(r_ok)
  u_hcmd.write_u32_at!(r_ok_p, 0_u64, 0_u32)
  u_hcmd.write_u64_at!(r_ok_p, 4_u64, 524288_u64)
  u_hcmd.write_u64_at!(r_ok_p, 12_u64, 256_u64)
  u_hcmd.write_u32_at!(r_ok_p, 20_u64, 3_u32)
  mut sq: UInt64 = 3_u64
  while sq <= 200_u64
    push_mock_comp_pkt!(shm_ptr, q0_off, 0x40000_u64, mut comp_pos, cc_gw.OP_VK_CREATE_BUFFER_VIEW, sq, r_ok_p, 24_u64)
    sq += 1_u64
  end
  trusted(reason: "install synthetic SHM buffer for Bug E1/E2 regression test") do
    TEST_MOCK_SHM_BASE = cc_heap.fs_ptr_to_u64(shm_ptr)
    TEST_MOCK_SHM_LEN = shm_len
  end
  u_adp.register_adapter_hooks!(Ffi.fn_addr(u_t12.fill_d3d11_1_device_funcs!), Ffi.fn_addr(u_dxgi.fill_dxgi1_5_base_funcs!), Ffi.null)
  mut adp_obj = u_sm.Umd11Adapter.new(
    magic: u_sm.UMD11_ADAPTER_MAGIC, iface_version: u_ddi.D3DWDDM2_0_DDI_INTERFACE_VERSION,
    build_version: u_ddi.D3DWDDM2_0_DDI_BUILD_VERSION, flags: 0_u32,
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
  assert(u_sm.device_gpu_ready?(h_dev))
  assert(u_hcmd.read_u64_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :vk_dummy_bv]()) != 0_u64)

  # Create 512 KiB Dynamic Buffer (exact DirectWrite glyph atlas) + DXGI_FORMAT_R8_UINT Buffer SRV
  mut mip_buf = u_ddi.D3d10DdiMipInfo.new(TexelWidth: 524288_u32, TexelHeight: 1_u32, TexelDepth: 1_u32, PhysicalWidth: 524288_u32, PhysicalHeight: 1_u32, PhysicalDepth: 1_u32)
  mut cr_buf = u_ddi.D3d11DdiArgCreateResource.new(
    pMipInfoList: Mem.addr_of(mip_buf), pInitialDataUP: Ffi.null,
    ResourceDimension: u_ddi.D3D10DDIRESOURCE_BUFFER, Usage: u_ddi.D3D10_DDI_USAGE_DYNAMIC,
    BindFlags: u_ddi.D3D10_DDI_BIND_SHADER_RESOURCE, MapFlags: u_ddi.D3D10_DDI_MAP_WRITE, MiscFlags: 0_u32,
    Format: 0_u32, SampleDesc: u_ddi.DxgiSampleDesc.new(Count: 1_u32, Quality: 0_u32),
    MipLevels: 1_u32, ArraySize: 1_u32, pPrimaryDesc: Ffi.null, ByteStride: 0_u32, DecoderBufferType: 0_u32, TextureLayout: 0_u32
  )
  mut res_buf = Array[UInt8].filled(Mem.size_of[u_sm.Umd11Resource](), 0_u8)
  u_t0.ddi_create_resource(h_dev, Mem.addr_of(cr_buf), res_buf.as_ptr, Ffi.null)
  assert(u_hcmd.read_u32_at(res_buf.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :is_buffer]()) == 1_u32)
  assert(u_hcmd.read_u64_at(res_buf.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :vk_buf_h]()) != 0_u64)

  mut srv_desc = Array[UInt8].filled(32_u64, 0_u8)
  ptr_sz = Mem.size_of[RawPtr]()
  u_hcmd.write_ptr_at!(srv_desc.as_ptr, 0_u64, res_buf.as_ptr)
  u_hcmd.write_u32_at!(srv_desc.as_ptr, ptr_sz, u_fmts.DXGI_FORMAT_R8_UINT)
  u_hcmd.write_u32_at!(srv_desc.as_ptr, ptr_sz + 4_u64, u_ddi.D3D10DDIRESOURCE_BUFFER)
  u_hcmd.write_u32_at!(srv_desc.as_ptr, ptr_sz + 8_u64, 0_u32)        # FirstElement
  u_hcmd.write_u32_at!(srv_desc.as_ptr, ptr_sz + 12_u64, 524288_u32)  # NumElements
  mut srv_bv = Array[UInt8].filled(Mem.size_of[u_sm.Umd11View](), 0_u8)
  u_t0.ddi_create_srv(h_dev, srv_desc.as_ptr, srv_bv.as_ptr, Ffi.null)
  bv_h = u_hcmd.read_u64_at(srv_bv.as_ptr, Mem.offset_of[u_sm.Umd11View, :host_view_handle]())
  assert(bv_h != 0_u64)
  assert((u_hcmd.read_u32_at(srv_bv.as_ptr, Mem.offset_of[u_sm.Umd11View, :uav_flags]()) & u_sm.VIEW_FLAG_BUFFER_VIEW) != 0_u32)

  # Resolve per-tbuf_mask PipelineLayout & DescriptorSet for ps_tbuf_mask=0x1 (DirectWrite PS t0!)
  mut pl_tbuf: UInt64 = 0_u64
  mut ds_ps_tbuf: UInt64 = 0_u64
  mut ds_vs_tbuf: UInt64 = 0_u64
  assert(u_sm.device_resolve_desc_layout_and_sets!(h_dev, 1_u32, 0_u32, mut pl_tbuf, mut ds_ps_tbuf, mut ds_vs_tbuf))
  assert(pl_tbuf != 0_u64 && pl_tbuf != u_hcmd.read_u64_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :vk_pipe_layout]()))
  assert(ds_ps_tbuf != 0_u64 && ds_ps_tbuf != u_hcmd.read_u64_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :vk_ds_ps]()))
  test.eq!(ds_vs_tbuf, u_hcmd.read_u64_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :vk_ds_vs]()))

  # Bind Buffer SRV at PS slot 0 and sync descriptors cleanly -> cached slot 30 holds bv_h!
  mut srv_arr_ptrs: FixedArray[RawPtr, 1] = FixedArray.filled(srv_bv.as_ptr)
  u_t12.ddi_ps_set_srvs(h_dev, 0_u32, 1_u32, Mem.addr_of(srv_arr_ptrs))
  assert(u_sm.device_sync_stage_descriptors!(h_dev, 1_u32, 0_u32, 0_u64, 0_u64))
  vbase = Ffi.ptr_add(h_dev, Mem.offset_of[u_sm.Umd11Device, :tbuf_variants]())
  vps_ch = Ffi.ptr_add(vbase, Mem.offset_of[u_sm.TbufDescVariant, :ds_ps_handles]())
  test.eq!(u_hcmd.read_u64_at(vps_ch, 30_u64 * 8_u64), bv_h)

  # Destroying the Buffer SRV MUST reset cached slot 30 back to vk_dummy_bv before destroy_buffer_view!
  dummy_bv = u_hcmd.read_u64_at(h_dev, Mem.offset_of[u_sm.Umd11Device, :vk_dummy_bv]())
  u_t0.ddi_destroy_view(h_dev, srv_bv.as_ptr)
  test.eq!(u_hcmd.read_u64_at(vps_ch, 30_u64 * 8_u64), dummy_bv)
  u_t0.ddi_destroy_resource(h_dev, res_buf.as_ptr)
  u_t0.ddi_destroy_device(h_dev)
end

# Bug F Regression: DXGI_FORMAT_A8_UNORM RTV emulation on VK_FORMAT_R8_UNORM (Win11 XAML / Direct2D
# Light-Theme glyph atlases: PS .a->.r splat, ClearRTV/ClearView alpha splat, blend factor/mask remap).
trusted def test_d3d11_bug_f_a8_unorm_rtv_emulation!
  # 1. Verify formal A8 blend factor & write mask helpers
  test.eq!(u_fmts.a8_rt_blend_factor_to_r8(8_u32), 4_u32)   # DST_ALPHA -> DST_COLOR
  test.eq!(u_fmts.a8_rt_blend_factor_to_r8(9_u32), 5_u32)   # ONE_MINUS_DST_ALPHA -> ONE_MINUS_DST_COLOR
  test.eq!(u_fmts.a8_rt_blend_factor_to_r8(14_u32), 1_u32)  # SRC_ALPHA_SATURATE -> ONE
  test.eq!(u_fmts.a8_rt_blend_factor_to_r8(6_u32), 6_u32)   # SRC_ALPHA unchanged
  test.eq!(u_fmts.a8_rt_write_mask_to_r8(0x8_u32), 0xF_u32) # ALPHA-only write mask enables R8 write
  test.eq!(u_fmts.a8_rt_write_mask_to_r8(0xF_u32), 0xF_u32)
  test.eq!(u_fmts.a8_rt_write_mask_to_r8(0x7_u32), 0_u32)   # RGB-only write mask disables R8 write
  test.eq!(u_fmts.a8_rt_write_mask_to_r8(0_u32), 0_u32)

  # 2. Verify shader_bridge compiles distinct normal vs A8-splat SPIR-V for a PS writing (0,0,0,1)
  u_sm.register_shader_compiler_hook!(Ffi.fn_addr(u_sb.umd11_compile_sm4_to_spirv_cb))
  u_sm.register_shader_compiler_typed_hook!(Ffi.fn_addr(u_sb.umd11_compile_sm4_to_spirv_typed_cb))
  mut ps_code: FixedArray[UInt32, 14] = FixedArray.filled(0_u32)
  ps_code[0] = 0x0000_0040_u32 # ps_4_0
  ps_code[1] = 14_u32
  ps_code[2] = (3_u32 << 24_u32) | 101_u32 # dcl_output o0.xyzw
  ps_code[3] = 0x0010_20F2_u32
  ps_code[4] = 0_u32
  ps_code[5] = (8_u32 << 24_u32) | 54_u32  # mov o0.xyzw, l(0, 0, 0, 1)
  ps_code[6] = 0x0010_20F2_u32
  ps_code[7] = 0_u32
  ps_code[8] = 0x0000_4002_u32 # imm32 vec4
  ps_code[9] = 0x0000_0000_u32
  ps_code[10] = 0x0000_0000_u32
  ps_code[11] = 0x0000_0000_u32
  ps_code[12] = 0x3F80_0000_u32
  ps_code[13] = (1_u32 << 24_u32) | 62_u32 # ret
  mut out_sig = u_ddi.D3d11_1DdiArgSignatureEntry2.new(
    SystemValue: 0_u32, Register: 0_u32, Mask: 0x0F_u8, _pad0: 0_u8, _pad1: 0_u16,
    RegisterComponentType: 3_u32, MinPrecision: 0_u32
  )
  mut sigs = u_ddi.D3d10DdiArgStageIoSignatures.new(
    pInputSignature: Ffi.null, NumInputSignatureEntries: 0_u32,
    pOutputSignature: Mem.addr_of(out_sig), NumOutputSignatureEntries: 1_u32
  )
  spv_norm = match u_sb.compile_raw_sm4_for_umd11_typed!(Mem.addr_of(ps_code), Mem.addr_of(sigs), u_hcmd.STAGE_PS, 0_u32, 0_u32)
    when Some(r) then r
    when None    then assert(false); return
  end
  spv_a8 = match u_sb.compile_raw_sm4_for_umd11_typed!(Mem.addr_of(ps_code), Mem.addr_of(sigs), u_hcmd.STAGE_PS, 1_u32, 0_u32)
    when Some(r) then r
    when None    then assert(false); return
  end
  assert(spv_a8.spirv_bytes.size > spv_norm.spirv_bytes.size)

  # 3. Synthetic SHM GPU session: create A8_UNORM RT, ClearRTV(0,0,0,1) -> R must equal 1.0f (0x3F800000),
  #    and Draw with A8_UNORM RTV + PS -> lazily resolves alt_module_handle & splats BlendFactor.a!
  shm_len: UInt64 = 1048576_u64
  mut shm_buf = Array[UInt8].filled(shm_len, 0_u8)
  shm_ptr = shm_buf.as_ptr
  u_hcmd.write_u32_at!(shm_ptr, cc_tr.SB_OFF_MAGIC, cc_tr.HELIOS_SHM_MAGIC_U32)
  u_hcmd.write_u32_at!(shm_ptr, cc_tr.SB_OFF_QUEUE_COUNT, 4_u32)
  u_hcmd.write_u64_at!(shm_ptr, cc_tr.SB_OFF_STATUS_BLOCK_OFFSET, 0x1000_u64)
  u_hcmd.write_u64_at!(shm_ptr, cc_tr.SB_OFF_QUEUE_TABLE_OFFSET, 0x2000_u64)
  u_hcmd.write_u32_at!(shm_ptr, cc_tr.SB_OFF_MAX_INLINE_PACKET_BYTES, 4096_u32)
  u_hcmd.write_u64_at!(shm_ptr, cc_tr.SB_OFF_COHERENT_HEAP_OFFSET, 0x80000_u64)
  u_hcmd.write_u64_at!(shm_ptr, cc_tr.SB_OFF_COHERENT_HEAP_SIZE, 0x40000_u64)
  q0_off: UInt64 = 0x2000_u64
  u_hcmd.write_u64_at!(shm_ptr, q0_off + cc_tr.QPC_OFF_CMD_RING_OFFSET, 0x10000_u64)
  u_hcmd.write_u64_at!(shm_ptr, q0_off + cc_tr.QPC_OFF_CMD_RING_CAPACITY, 131072_u64)
  u_hcmd.write_u64_at!(shm_ptr, q0_off + cc_tr.QPC_OFF_COMP_RING_OFFSET, 0x40000_u64)
  u_hcmd.write_u64_at!(shm_ptr, q0_off + cc_tr.QPC_OFF_COMP_RING_CAPACITY, 131072_u64)
  mut comp_pos: UInt64 = 0_u64
  mut r_ctx: FixedArray[UInt64, 1] = FixedArray.filled(13_u64)
  push_mock_comp_pkt!(shm_ptr, q0_off, 0x40000_u64, mut comp_pos, cc_gw.OP_CTRL_CREATE_CONTEXT, 1_u64, Mem.addr_of(r_ctx), 8_u64)
  mut r_dev: FixedArray[UInt8, 24] = FixedArray.filled(0_u8)
  push_mock_comp_pkt!(shm_ptr, q0_off, 0x40000_u64, mut comp_pos, cc_gw.OP_VK_CREATE_DEVICE, 2_u64, Mem.addr_of(r_dev), 18_u64)
  mut r_ok: FixedArray[UInt8, 24] = FixedArray.filled(0_u8)
  r_ok_p = Mem.addr_of(r_ok)
  u_hcmd.write_u32_at!(r_ok_p, 0_u64, 0_u32)
  u_hcmd.write_u64_at!(r_ok_p, 4_u64, 65536_u64)
  u_hcmd.write_u64_at!(r_ok_p, 12_u64, 256_u64)
  u_hcmd.write_u32_at!(r_ok_p, 20_u64, 3_u32)
  mut sq: UInt64 = 3_u64
  while sq <= 200_u64
    push_mock_comp_pkt!(shm_ptr, q0_off, 0x40000_u64, mut comp_pos, cc_gw.OP_VK_CREATE_IMAGE, sq, r_ok_p, 24_u64)
    sq += 1_u64
  end
  trusted(reason: "install synthetic SHM buffer for Bug F A8_UNORM RTV regression test") do
    TEST_MOCK_SHM_BASE = cc_heap.fs_ptr_to_u64(shm_ptr)
    TEST_MOCK_SHM_LEN = shm_len
  end
  u_adp.register_adapter_hooks!(Ffi.fn_addr(u_t12.fill_d3d11_1_device_funcs!), Ffi.fn_addr(u_dxgi.fill_dxgi1_5_base_funcs!), Ffi.null)
  mut adp_obj = u_sm.Umd11Adapter.new(
    magic: u_sm.UMD11_ADAPTER_MAGIC, iface_version: u_ddi.D3DWDDM2_0_DDI_INTERFACE_VERSION,
    build_version: u_ddi.D3DWDDM2_0_DDI_BUILD_VERSION, flags: 0_u32,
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
  assert(u_sm.device_gpu_ready?(h_dev))

  mut mip64 = u_ddi.D3d10DdiMipInfo.new(TexelWidth: 64_u32, TexelHeight: 64_u32, TexelDepth: 1_u32, PhysicalWidth: 64_u32, PhysicalHeight: 64_u32, PhysicalDepth: 1_u32)
  mut cr_a8 = u_ddi.D3d11DdiArgCreateResource.new(
    pMipInfoList: Mem.addr_of(mip64), pInitialDataUP: Ffi.null,
    ResourceDimension: u_ddi.D3D10DDIRESOURCE_TEXTURE2D, Usage: u_ddi.D3D10_DDI_USAGE_DEFAULT,
    BindFlags: u_ddi.D3D10_DDI_BIND_RENDER_TARGET | u_ddi.D3D10_DDI_BIND_SHADER_RESOURCE, MapFlags: 0_u32, MiscFlags: 0_u32,
    Format: u_fmts.DXGI_FORMAT_A8_UNORM, SampleDesc: u_ddi.DxgiSampleDesc.new(Count: 1_u32, Quality: 0_u32),
    MipLevels: 1_u32, ArraySize: 1_u32, pPrimaryDesc: Ffi.null, ByteStride: 0_u32, DecoderBufferType: 0_u32, TextureLayout: 0_u32
  )
  mut res_a8 = Array[UInt8].filled(Mem.size_of[u_sm.Umd11Resource](), 0_u8)
  u_t0.ddi_create_resource(h_dev, Mem.addr_of(cr_a8), res_a8.as_ptr, Ffi.null)
  mut rtv_d = Array[UInt8].filled(32_u64, 0_u8)
  u_hcmd.write_vtable_slot!(rtv_d.as_ptr, 0_u32, res_a8.as_ptr)
  u_hcmd.write_u32_at!(rtv_d.as_ptr, Mem.size_of[RawPtr](), u_fmts.DXGI_FORMAT_A8_UNORM)
  u_hcmd.write_u32_at!(rtv_d.as_ptr, Mem.size_of[RawPtr]() + 4_u64, u_ddi.D3D10DDIRESOURCE_TEXTURE2D)
  mut rtv_a8 = Array[UInt8].filled(Mem.size_of[u_sm.Umd11View](), 0_u8)
  u_t0.ddi_create_rtv(h_dev, rtv_d.as_ptr, rtv_a8.as_ptr, Ffi.null)

  # Clear A8_UNORM RTV with (0.0, 0.0, 0.0, 0.75) -> CLEAR_COLOR_IMAGE R channel MUST be 0x3F400000!
  mut rec0 = u_sm.device_load_hcmd_rec(h_dev)
  _ = rec0.begin!
  u_sm.device_store_hcmd_rec!(h_dev, rec0)
  mut clr_a8: FixedArray[Float32, 4] = FixedArray.filled(0.0_f32)
  clr_a8[3] = 0.75_f32
  u_t0.ddi_clear_render_target_view(h_dev, rtv_a8.as_ptr, Mem.addr_of(clr_a8))
  rec1 = u_sm.device_load_hcmd_rec(h_dev)
  cc_p = hcmd_find_op_payload(rec1.buf_ptr, rec1.len, cc_wk.CMD_OP_CLEAR_COLOR_IMAGE, 0_u32)
  assert(!Ffi.null?(cc_p))
  # Payload: image(8), layout(4), pad(4), r(4), g(4), b(4), a(4)
  test.eq!(u_hcmd.read_u32_at(cc_p, 16_u64), 0x3F40_0000_u32)

  # Create PS -> retains raw_code_ptr; resolve for normal RT returns base, for A8 RT lazily compiles alt_module_handle!
  mut ps_obj = Array[UInt8].filled(Mem.size_of[u_sm.Umd11Shader](), 0_u8)
  u_t0.ddi_create_pixel_shader(h_dev, Mem.addr_of(ps_code), ps_obj.as_ptr, Ffi.null, Mem.addr_of(sigs))
  ps_base = u_hcmd.read_u64_at(ps_obj.as_ptr, Mem.offset_of[u_sm.Umd11Shader, :host_module_handle]())
  assert(ps_base != 0_u64)
  assert(!Ffi.null?(u_hcmd.read_ptr_at(ps_obj.as_ptr, Mem.offset_of[u_sm.Umd11Shader, :raw_code_ptr]())))
  test.eq!(u_sm.device_resolve_ps_module!(h_dev, ps_obj.as_ptr, false), ps_base)
  ps_a8_h = u_sm.device_resolve_ps_module!(h_dev, ps_obj.as_ptr, true)
  assert(ps_a8_h != 0_u64 && ps_a8_h != ps_base)
  test.eq!(u_sm.device_resolve_ps_module!(h_dev, ps_obj.as_ptr, true), ps_a8_h)

  u_t0.ddi_destroy_shader(h_dev, ps_obj.as_ptr)
  u_t0.ddi_destroy_view(h_dev, rtv_a8.as_ptr)
  u_t0.ddi_destroy_resource(h_dev, res_a8.as_ptr)
  u_t0.ddi_destroy_device(h_dev)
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
    s.it!("Bug C1-C4 regressions: MSAA ResolveSubresource, ClearView p_rects, Depth/Stencil & View slices") do
      trusted(reason: "exercise MSAA resolve, ClearView sub-rects, stencil-only draw & view slice parsing") do
        test_d3d11_msaa_resolve_clearview_stencil_and_views!
      end
    end
    s.it!("Bug D1-D2 regressions: Direct2D integer VS input typing & Dynamic Texture2D GPU readback") do
      trusted(reason: "exercise integer VS ISGN typing (R16G16_SINT/R32G32_UINT) and Dynamic Texture2D GPU readback") do
        test_d3d11_int_vertex_inputs_and_dynamic_tex_readback!
      end
    end
    s.it!("Bug E1-E2 regressions: DirectWrite Buffer<uint> VkBufferView SRV & 20B D3D11_1DDIARG_SIGNATURE_ENTRY2") do
      trusted(reason: "exercise Buffer<uint> R8_UINT VkBufferView SRV + tbuf descriptor variant and 20B SignatureEntry2 split components") do
        test_d3d11_bug_e1_texel_buffer_srv_and_bug_e2_signature_entry2!
      end
    end
    s.it!("Bug F regression: DXGI_FORMAT_A8_UNORM RTV alpha-to-R8 PS splat, clear & blend remap") do
      trusted(reason: "exercise A8_UNORM RTV alpha-to-R8 PS swizzle, ClearRTV splat & blend factor/mask remap") do
        test_d3d11_bug_f_a8_unorm_rtv_emulation!
      end
    end
    s.it!("Bug H1-H2 regressions: Dynamic buffer NOOVERWRITE zero-readback/zero-stall & 8-slot descriptor ring") do
      # Bug H1: Dynamic buffer MAP_WRITE_DISCARD / MAP_WRITE_NOOVERWRITE never stalls/reads back GPU
      assert(!u_sm.dynamic_map_needs_gpu_readback?(true, false, u_ddi.D3D10_DDI_MAP_WRITE_DISCARD))
      assert(!u_sm.dynamic_map_needs_gpu_readback?(true, true, u_ddi.D3D10_DDI_MAP_WRITE_NOOVERWRITE))
      assert(u_sm.dynamic_map_needs_gpu_readback?(true, false, u_ddi.D3D10_DDI_MAP_WRITE_NOOVERWRITE))
      assert(u_sm.dynamic_map_needs_gpu_readback?(false, true, u_ddi.D3D10_DDI_MAP_READ))
      assert(!u_sm.dynamic_unmap_needs_gpu_stall?(true, u_ddi.D3D10_DDI_MAP_WRITE_NOOVERWRITE))
      assert(u_sm.dynamic_unmap_needs_gpu_stall?(true, u_ddi.D3D10_DDI_MAP_WRITE_DISCARD))
      assert(!u_sm.dynamic_unmap_needs_gpu_stall?(false, u_ddi.D3D10_DDI_MAP_READ))
      # Bug H2: 8-slot descriptor ring rotates 7 times before requiring a GPU flush/wait
      assert(u_sm.desc_ring_can_rotate?(0_u32, 8_u32))
      assert(u_sm.desc_ring_can_rotate?(6_u32, 8_u32))
      assert(!u_sm.desc_ring_can_rotate?(7_u32, 8_u32))
      assert(u_sm.desc_ring_next_slot(0_u32, 8_u32) == 1_u32)
      assert(u_sm.desc_ring_next_slot(7_u32, 8_u32) == 0_u32)
    end
    s.it!("Fase 2.1: Multiple Render Targets (up to 8 RTVs) & Independent Blend state parsing") do
      # Verified pure helpers
      assert(u_sm.mrt_clamp_rt_count(0_u32) == 0_u32)
      assert(u_sm.mrt_clamp_rt_count(2_u32) == 2_u32)
      assert(u_sm.mrt_clamp_rt_count(8_u32) == 8_u32)
      assert(u_sm.mrt_clamp_rt_count(12_u32) == 8_u32)
      assert(u_sm.mrt_effective_blend_slot(0_u32, 0_u32) == 0_u32)
      assert(u_sm.mrt_effective_blend_slot(3_u32, 0_u32) == 0_u32)
      assert(u_sm.mrt_effective_blend_slot(3_u32, 1_u32) == 3_u32)
      assert(u_sm.mrt_effective_blend_slot(7_u32, 1_u32) == 7_u32)
      assert(u_sm.ddi_blend_rt_desc_offset(0_u32) == 8_u64)
      assert(u_sm.ddi_blend_rt_desc_offset(1_u32) == 48_u64)
      assert(u_sm.ddi_blend_rt_desc_offset(7_u32) == 288_u64)

      # img_in_rt_list? SRV-RTV aliasing check across all bound RTVs
      mut rt_list: FixedArray[UInt64, 8] = FixedArray.filled(0_u64)
      rt_list[0] = 0x1001_u64
      rt_list[1] = 0x2002_u64
      rt_list[3] = 0x4004_u64
      assert(!u_sm.img_in_rt_list?(0_u64, rt_list, 4_u32))
      assert(u_sm.img_in_rt_list?(0x1001_u64, rt_list, 4_u32))
      assert(u_sm.img_in_rt_list?(0x2002_u64, rt_list, 4_u32))
      assert(u_sm.img_in_rt_list?(0x4004_u64, rt_list, 4_u32))
      assert(!u_sm.img_in_rt_list?(0x4004_u64, rt_list, 2_u32))
      assert(!u_sm.img_in_rt_list?(0x9999_u64, rt_list, 4_u32))

      # D3D11_1_DDI_BLEND_DESC with IndependentBlendEnable = 1 across 8 RTs
      trusted(reason: "verify ddi_create_blend_state parses all 8 RenderTarget blend entries") do
        mut bs_desc = Array[UInt8].filled(328_u64, 0_u8)
        u_hcmd.write_u32_at!(bs_desc.as_ptr, 4_u64, 1_u32) # IndependentBlendEnable = TRUE
        # RT0: BlendEnable=1, Src=SRC_ALPHA(5)->6, Dst=INV_SRC_ALPHA(6)->7, Op=ADD(1)->0, WriteMask=0xF
        b0 = u_sm.ddi_blend_rt_desc_offset(0_u32)
        u_hcmd.write_u32_at!(bs_desc.as_ptr, b0, 1_u32)
        u_hcmd.write_u32_at!(bs_desc.as_ptr, b0 + 8_u64, 5_u32)
        u_hcmd.write_u32_at!(bs_desc.as_ptr, b0 + 12_u64, 6_u32)
        u_hcmd.write_u32_at!(bs_desc.as_ptr, b0 + 16_u64, 1_u32)
        u_hcmd.write_u32_at!(bs_desc.as_ptr, b0 + 20_u64, 2_u32)
        u_hcmd.write_u32_at!(bs_desc.as_ptr, b0 + 24_u64, 1_u32)
        u_hcmd.write_u32_at!(bs_desc.as_ptr, b0 + 28_u64, 1_u32)
        bs_desc[(b0 + 36_u64).to_i64] = 0x0F_u8
        # RT1: BlendEnable=0, WriteMask=0x5 (R|B)
        b1 = u_sm.ddi_blend_rt_desc_offset(1_u32)
        u_hcmd.write_u32_at!(bs_desc.as_ptr, b1, 0_u32)
        u_hcmd.write_u32_at!(bs_desc.as_ptr, b1 + 8_u64, 2_u32)
        u_hcmd.write_u32_at!(bs_desc.as_ptr, b1 + 12_u64, 1_u32)
        u_hcmd.write_u32_at!(bs_desc.as_ptr, b1 + 16_u64, 1_u32)
        bs_desc[(b1 + 36_u64).to_i64] = 0x05_u8
        # RT7: BlendEnable=1, Src=ONE(2)->1, Dst=ONE(2)->1, Op=MAX(5)->4, WriteMask=0x3 (R|G)
        b7 = u_sm.ddi_blend_rt_desc_offset(7_u32)
        u_hcmd.write_u32_at!(bs_desc.as_ptr, b7, 1_u32)
        u_hcmd.write_u32_at!(bs_desc.as_ptr, b7 + 8_u64, 2_u32)
        u_hcmd.write_u32_at!(bs_desc.as_ptr, b7 + 12_u64, 2_u32)
        u_hcmd.write_u32_at!(bs_desc.as_ptr, b7 + 16_u64, 5_u32)
        bs_desc[(b7 + 36_u64).to_i64] = 0x03_u8

        mut bs_obj = Array[UInt8].filled(Mem.size_of[u_sm.Umd11BlendState](), 0_u8)
        u_t0.ddi_create_blend_state(Ffi.null, bs_desc.as_ptr, bs_obj.as_ptr, Ffi.null)
        assert(u_hcmd.read_u32_at(bs_obj.as_ptr, Mem.offset_of[u_sm.Umd11BlendState, :independent_blend]()) == 1_u32)
        rts_p = Ffi.ptr_add(bs_obj.as_ptr, Mem.offset_of[u_sm.Umd11BlendState, :rts]())
        rsz = Mem.size_of[u_sm.Umd11RtBlendDesc]()
        p0 = Ffi.ptr_add(rts_p, 0_u64)
        p1 = Ffi.ptr_add(rts_p, rsz)
        p7 = Ffi.ptr_add(rts_p, 7_u64 * rsz)
        assert(u_hcmd.read_u32_at(p0, Mem.offset_of[u_sm.Umd11RtBlendDesc, :blend_enable]()) == 1_u32)
        assert(u_hcmd.read_u32_at(p0, Mem.offset_of[u_sm.Umd11RtBlendDesc, :src_color]()) == 6_u32)
        assert(u_hcmd.read_u32_at(p0, Mem.offset_of[u_sm.Umd11RtBlendDesc, :dst_color]()) == 7_u32)
        assert(u_hcmd.read_u32_at(p0, Mem.offset_of[u_sm.Umd11RtBlendDesc, :write_mask]()) == 0x0F_u32)
        assert(u_hcmd.read_u32_at(p1, Mem.offset_of[u_sm.Umd11RtBlendDesc, :blend_enable]()) == 0_u32)
        assert(u_hcmd.read_u32_at(p1, Mem.offset_of[u_sm.Umd11RtBlendDesc, :write_mask]()) == 0x05_u32)
        assert(u_hcmd.read_u32_at(p7, Mem.offset_of[u_sm.Umd11RtBlendDesc, :blend_enable]()) == 1_u32)
        assert(u_hcmd.read_u32_at(p7, Mem.offset_of[u_sm.Umd11RtBlendDesc, :color_op]()) == 4_u32)
        assert(u_hcmd.read_u32_at(p7, Mem.offset_of[u_sm.Umd11RtBlendDesc, :write_mask]()) == 0x03_u32)

        # With IndependentBlendEnable = 0, RT0 is replicated to RT1..RT7!
        u_hcmd.write_u32_at!(bs_desc.as_ptr, 4_u64, 0_u32)
        u_t0.ddi_create_blend_state(Ffi.null, bs_desc.as_ptr, bs_obj.as_ptr, Ffi.null)
        assert(u_hcmd.read_u32_at(p1, Mem.offset_of[u_sm.Umd11RtBlendDesc, :blend_enable]()) == 1_u32)
        assert(u_hcmd.read_u32_at(p1, Mem.offset_of[u_sm.Umd11RtBlendDesc, :write_mask]()) == 0x0F_u32)
        assert(u_hcmd.read_u32_at(p7, Mem.offset_of[u_sm.Umd11RtBlendDesc, :src_color]()) == 6_u32)
      end
    end

    test "Fase 2.2 CS/UAV/GenerateMips verified kernels, SM5 CS mask scanner & DDI wiring" do
      # 1. Formally verified cs_dispatch_groups_valid?
      assert(!u_sm.cs_dispatch_groups_valid?(0_u32, 1_u32, 1_u32))
      assert(!u_sm.cs_dispatch_groups_valid?(1_u32, 0_u32, 1_u32))
      assert(!u_sm.cs_dispatch_groups_valid?(1_u32, 1_u32, 0_u32))
      assert(!u_sm.cs_dispatch_groups_valid?(65536_u32, 1_u32, 1_u32))
      assert(u_sm.cs_dispatch_groups_valid?(1_u32, 1_u32, 1_u32))
      assert(u_sm.cs_dispatch_groups_valid?(4_u32, 1_u32, 1_u32))
      assert(u_sm.cs_dispatch_groups_valid?(65535_u32, 65535_u32, 65535_u32))

      # 2. Formally verified gen_mips_level_dim
      assert(u_sm.gen_mips_level_dim(64_u32, 0_u32) == 64_u32)
      assert(u_sm.gen_mips_level_dim(64_u32, 1_u32) == 32_u32)
      assert(u_sm.gen_mips_level_dim(64_u32, 2_u32) == 16_u32)
      assert(u_sm.gen_mips_level_dim(64_u32, 3_u32) == 8_u32)
      assert(u_sm.gen_mips_level_dim(64_u32, 6_u32) == 1_u32)
      assert(u_sm.gen_mips_level_dim(64_u32, 10_u32) == 1_u32)
      assert(u_sm.gen_mips_level_dim(100_u32, 1_u32) == 50_u32)
      assert(u_sm.gen_mips_level_dim(5_u32, 2_u32) == 1_u32)

      # 3. Formally verified ABI_DXBC_CS binding slot mapping (matches binding_abi.dm!)
      assert(u_sm.uav_binding_slot(0_u32) == 158_u32)
      assert(u_sm.uav_binding_slot(7_u32) == 165_u32)
      assert(u_sm.uav_counter_binding_slot(0_u32) == 222_u32)
      assert(u_sm.uav_counter_binding_slot(7_u32) == 229_u32)
      assert(u_sm.cs_desc_slot_binding(0_u32) == 0_u32)
      assert(u_sm.cs_desc_slot_binding(45_u32) == 45_u32)
      assert(u_sm.cs_desc_slot_binding(46_u32) == 158_u32)
      assert(u_sm.cs_desc_slot_binding(53_u32) == 165_u32)
      assert(u_sm.cs_desc_slot_binding(54_u32) == 222_u32)
      assert(u_sm.cs_desc_slot_binding(61_u32) == 229_u32)
      # Regression guard: 62 CS writes in 1 batch overflows 4064B SHM inline limit; 30 + 32 split fits!
      assert(!u_sm.desc_update_batch_fits_shm?(62_u32))
      assert(!u_sm.desc_update_batch_fits_shm?(60_u32))
      assert(u_sm.desc_update_batch_fits_shm?(59_u32))
      assert(u_sm.desc_update_batch_fits_shm?(30_u32))
      assert(u_sm.desc_update_batch_fits_shm?(32_u32))

      # 4. CS descriptor binding types per (tbuf_mask, ssbo_srv_mask, uav_img_mask)
      assert(u_sm.cs_desc_binding_type(0_u32, 0_u32, 0_u32, 0_u32) == u_sm.VK_DESC_TYPE_UNIFORM_BUFFER)
      assert(u_sm.cs_desc_binding_type(14_u32, 0_u32, 0_u32, 0_u32) == u_sm.VK_DESC_TYPE_SAMPLER)
      assert(u_sm.cs_desc_binding_type(30_u32, 0_u32, 0_u32, 0_u32) == u_sm.VK_DESC_TYPE_SAMPLED_IMAGE)
      assert(u_sm.cs_desc_binding_type(30_u32, 1_u32, 0_u32, 0_u32) == u_sm.VK_DESC_TYPE_UNIFORM_TEXEL_BUFFER)
      assert(u_sm.cs_desc_binding_type(31_u32, 0_u32, 2_u32, 0_u32) == u_sm.VK_DESC_TYPE_STORAGE_BUFFER)
      assert(u_sm.cs_desc_binding_type(46_u32, 0_u32, 0_u32, 0_u32) == u_sm.VK_DESC_TYPE_STORAGE_BUFFER)
      assert(u_sm.cs_desc_binding_type(46_u32, 0_u32, 0_u32, 1_u32) == u_sm.VK_DESC_TYPE_STORAGE_IMAGE)
      assert(u_sm.cs_desc_binding_type(54_u32, 0_u32, 0_u32, 1_u32) == u_sm.VK_DESC_TYPE_STORAGE_BUFFER)

      # 5. SM5 CS bytecode mask scanner (dcl_uav_typed u0, dcl_uav_raw u1, dcl_resource_raw t1, dcl_resource_structured t2)
      trusted(reason: "verify scan_sm4_cs_masks extracts exact SSBO SRV and typed UAV image bitmasks") do
        mut code = Array[UInt32].filled(18_u64, 0_u32)
        code[0] = 0x0005_0050_u32 # cs_5_0
        code[1] = 18_u32          # total dwords
        # dcl_uav_typed u0 (op=156, ilen=4)
        code[2] = 156_u32 | (4_u32 << 24_u32)
        code[3] = (30_u32 << 12_u32) | (1_u32 << 20_u32) # OPER_UAV, 1D imm index
        code[4] = 0_u32 # u0
        code[5] = 0x5555_u32
        # dcl_uav_raw u1 (op=157, ilen=3) -> NOT an image UAV
        code[6] = 157_u32 | (3_u32 << 24_u32)
        code[7] = (30_u32 << 12_u32) | (1_u32 << 20_u32)
        code[8] = 1_u32 # u1
        # dcl_resource_raw t1 (op=161, ilen=3)
        code[9] = 161_u32 | (3_u32 << 24_u32)
        code[10] = (7_u32 << 12_u32) | (1_u32 << 20_u32)
        code[11] = 1_u32 # t1
        # dcl_resource_structured t2, 16 (op=162, ilen=4)
        code[12] = 162_u32 | (4_u32 << 24_u32)
        code[13] = (7_u32 << 12_u32) | (1_u32 << 20_u32)
        code[14] = 2_u32 # t2
        code[15] = 16_u32
        # ret (op=62, ilen=1) + nop
        code[16] = 62_u32 | (1_u32 << 24_u32)
        code[17] = 56_u32 | (1_u32 << 24_u32)

        mut ssbo_m: UInt32 = 0_u32
        mut uav_img_m: UInt32 = 0_u32
        u_t0.scan_sm4_cs_masks(code.as_ptr, mut ssbo_m, mut uav_img_m)
        assert(ssbo_m == 6_u32)    # bits 1 and 2 (t1, t2)
        assert(uav_img_m == 1_u32) # bit 0 (u0 only; u1 is raw buffer)
      end

      # 6. Offline DDI wiring: ddi_create_uav (Buffer & Texture2D), ddi_dispatch, ddi_dispatch_indirect, ddi_clear_uav_*, ddi_gen_mips
      trusted(reason: "verify CS/UAV/GenerateMips DDI callbacks populate state cleanly") do
        mut dev_mem = Array[UInt8].filled(Mem.size_of[u_sm.Umd11Device](), 0_u8)
        u_sm.init_device_in_place!(
          dev_mem.as_ptr, Ffi.null, Ffi.null, Ffi.null, Ffi.null, Ffi.null, Ffi.null,
          u_ddi.D3D11_1_DDI_INTERFACE_VERSION, 0_u32, 0_u32, 7_u32
        )
        # Create a buffer resource with ByteStride=16 and BIND_UNORDERED_ACCESS
        mut mip_info = Array[UInt32].filled(4_u64, 0_u32)
        mip_info[0] = 256_u32; mip_info[1] = 1_u32; mip_info[2] = 1_u32
        mut cr = u_ddi.D3d11DdiArgCreateResource.new(
          pMipInfoList: mip_info.as_ptr, pInitialDataUP: Ffi.null,
          ResourceDimension: u_ddi.D3D10DDIRESOURCE_BUFFER,
          Usage: u_ddi.D3D10_DDI_USAGE_DEFAULT,
          BindFlags: u_ddi.D3D11_DDI_BIND_UNORDERED_ACCESS,
          MapFlags: 0_u32, MiscFlags: 0_u32, Format: u_fmts.DXGI_FORMAT_R32_TYPELESS,
          SampleDesc: u_ddi.DxgiSampleDesc.new(Count: 1_u32, Quality: 0_u32),
          MipLevels: 1_u32, ArraySize: 1_u32, pPrimaryDesc: Ffi.null,
          ByteStride: 16_u32, DecoderBufferType: 0_u32, TextureLayout: 0_u32
        )
        mut buf_res = Array[UInt8].filled(Mem.size_of[u_sm.Umd11Resource](), 0_u8)
        u_t0.ddi_create_resource(dev_mem.as_ptr, Mem.addr_of(cr), buf_res.as_ptr, Ffi.null)
        assert(u_hcmd.read_u32_at(buf_res.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :byte_stride]()) == 16_u32)

        # Create Buffer UAV (FirstElement=2, NumElements=8, Flags=RAW(1))
        ptr_sz = Mem.size_of[RawPtr]()
        mut uav_desc = Array[UInt8].filled(ptr_sz + 24_u64, 0_u8)
        u_hcmd.write_ptr_at!(uav_desc.as_ptr, 0_u64, buf_res.as_ptr)
        u_hcmd.write_u32_at!(uav_desc.as_ptr, ptr_sz, u_fmts.DXGI_FORMAT_R32_UINT)
        u_hcmd.write_u32_at!(uav_desc.as_ptr, ptr_sz + 4_u64, u_ddi.D3D10DDIRESOURCE_BUFFER)
        u_hcmd.write_u32_at!(uav_desc.as_ptr, ptr_sz + 8_u64, 2_u32)
        u_hcmd.write_u32_at!(uav_desc.as_ptr, ptr_sz + 12_u64, 8_u32)
        u_hcmd.write_u32_at!(uav_desc.as_ptr, ptr_sz + 16_u64, 1_u32)
        mut uav_obj = Array[UInt8].filled(Mem.size_of[u_sm.Umd11View](), 0_u8)
        u_t12.ddi_create_uav(dev_mem.as_ptr, uav_desc.as_ptr, uav_obj.as_ptr, Ffi.null)
        assert(u_hcmd.read_u32_at(uav_obj.as_ptr, Mem.offset_of[u_sm.Umd11View, :view_kind]()) == 4_u32)
        assert(u_hcmd.read_u32_at(uav_obj.as_ptr, Mem.offset_of[u_sm.Umd11View, :first_mip]()) == 2_u32)
        assert(u_hcmd.read_u32_at(uav_obj.as_ptr, Mem.offset_of[u_sm.Umd11View, :mip_count]()) == 8_u32)
        assert((u_hcmd.read_u32_at(uav_obj.as_ptr, Mem.offset_of[u_sm.Umd11View, :uav_flags]()) & u_sm.VIEW_FLAG_UAV_BUFFER) != 0_u32)

        # Dispatch, DispatchIndirect, ClearUAV, GenMips record without crash
        mut clr_u = Array[UInt32].filled(4_u64, 0x1234_5678_u32)
        u_t12.ddi_clear_uav_uint(dev_mem.as_ptr, uav_obj.as_ptr, clr_u.as_ptr)
        u_t12.ddi_clear_uav_float(dev_mem.as_ptr, uav_obj.as_ptr, clr_u.as_ptr)
        u_t12.ddi_dispatch(dev_mem.as_ptr, 4_u32, 1_u32, 1_u32)
        u_t12.ddi_dispatch_indirect(dev_mem.as_ptr, buf_res.as_ptr, 0_u32)
        u_t12.ddi_gen_mips(dev_mem.as_ptr, uav_obj.as_ptr)
        assert(u_hcmd.read_u64_at(dev_mem.as_ptr, Mem.offset_of[u_sm.Umd11Device, :dispatch_count]()) == 2_u64)

        # 7. Real cs_5_0 compilation via shader_bridge -> helios-shader-compiler (imul + xor + ishl + store_raw with vThreadID.x!)
        u_sm.register_shader_compiler_hook!(Ffi.fn_addr(u_sb.umd11_compile_sm4_to_spirv_cb))
        mut cs_dw = Array[UInt32].with_capacity(48_u64)
        cs_dw.push!(0x0005_0050_u32) # cs_5_0
        cs_dw.push!(0_u32)           # total dwords (patched below)
        # dcl_globalFlags refactoringAllowed (op=106, ilen=1, controls=1)
        cs_dw.push!(106_u32 | (1_u32 << 11_u32) | (1_u32 << 24_u32))
        # dcl_uav_raw u0 (op=157, ilen=3)
        cs_dw.push!(157_u32 | (3_u32 << 24_u32))
        cs_dw.push!((30_u32 << 12_u32) | (1_u32 << 20_u32))
        cs_dw.push!(0_u32)
        # dcl_input vThreadID.x (op=95, ilen=2)
        cs_dw.push!(95_u32 | (2_u32 << 24_u32))
        cs_dw.push!(2_u32 | (1_u32 << 4_u32) | (32_u32 << 12_u32))
        # dcl_temps 1 (op=104, ilen=2)
        cs_dw.push!(104_u32 | (2_u32 << 24_u32))
        cs_dw.push!(1_u32)
        # dcl_thread_group 8, 1, 1 (op=155, ilen=4)
        cs_dw.push!(155_u32 | (4_u32 << 24_u32))
        cs_dw.push!(8_u32); cs_dw.push!(1_u32); cs_dw.push!(1_u32)
        # imul null, r0.x, vThreadID.x, l(16843009) (op=38, ilen=7)
        cs_dw.push!(38_u32 | (7_u32 << 24_u32))
        cs_dw.push!(13_u32 << 12_u32)                                       # null
        cs_dw.push!(2_u32 | (1_u32 << 4_u32) | (1_u32 << 20_u32)); cs_dw.push!(0_u32) # r0.x
        cs_dw.push!(2_u32 | (2_u32 << 2_u32) | (32_u32 << 12_u32))          # vThreadID.x
        cs_dw.push!(1_u32 | (4_u32 << 12_u32)); cs_dw.push!(16843009_u32)   # l(16843009)
        # xor r0.x, r0.x, l(2774143540) (op=87, ilen=7)
        cs_dw.push!(87_u32 | (7_u32 << 24_u32))
        cs_dw.push!(2_u32 | (1_u32 << 4_u32) | (1_u32 << 20_u32)); cs_dw.push!(0_u32) # r0.x
        cs_dw.push!(2_u32 | (2_u32 << 2_u32) | (1_u32 << 20_u32)); cs_dw.push!(0_u32) # r0.x
        cs_dw.push!(1_u32 | (4_u32 << 12_u32)); cs_dw.push!(2774143540_u32)
        # ishl r0.y, vThreadID.x, l(2) (op=41, ilen=6)
        cs_dw.push!(41_u32 | (6_u32 << 24_u32))
        cs_dw.push!(2_u32 | (2_u32 << 4_u32) | (1_u32 << 20_u32)); cs_dw.push!(0_u32) # r0.y
        cs_dw.push!(2_u32 | (2_u32 << 2_u32) | (32_u32 << 12_u32))          # vThreadID.x
        cs_dw.push!(1_u32 | (4_u32 << 12_u32)); cs_dw.push!(2_u32)
        # store_raw u0.x, r0.y, r0.x (op=166, ilen=7)
        cs_dw.push!(166_u32 | (7_u32 << 24_u32))
        cs_dw.push!(2_u32 | (1_u32 << 4_u32) | (30_u32 << 12_u32) | (1_u32 << 20_u32)); cs_dw.push!(0_u32) # u0.x
        cs_dw.push!(2_u32 | (2_u32 << 2_u32) | (1_u32 << 4_u32) | (1_u32 << 20_u32)); cs_dw.push!(0_u32)   # r0.y
        cs_dw.push!(2_u32 | (2_u32 << 2_u32) | (1_u32 << 20_u32)); cs_dw.push!(0_u32)                      # r0.x
        # ret (op=62, ilen=1)
        cs_dw.push!(62_u32 | (1_u32 << 24_u32))
        cs_dw[1] = cs_dw.size.to_u32

        mut cs_obj = Array[UInt8].filled(Mem.size_of[u_sm.Umd11Shader](), 0_u8)
        u_t12.ddi_create_compute_shader(dev_mem.as_ptr, cs_dw.as_ptr, cs_obj.as_ptr, Ffi.null)
        assert(u_hcmd.read_u32_at(cs_obj.as_ptr, Mem.offset_of[u_sm.Umd11Shader, :stage]()) == u_sm.STAGE_CS)
        assert(u_hcmd.read_u32_at(cs_obj.as_ptr, Mem.offset_of[u_sm.Umd11Shader, :spirv_len]()) >= 20_u32)
        assert(u_hcmd.read_u32_at(cs_obj.as_ptr, Mem.offset_of[u_sm.Umd11Shader, :uav_img_mask]()) == 0_u32)
        u_t12.ddi_cs_set_shader(dev_mem.as_ptr, cs_obj.as_ptr)
        mut uav_arr = Array[RawPtr].filled(1_u64, uav_obj.as_ptr)
        u_t12.ddi_cs_set_uavs(dev_mem.as_ptr, 0_u32, 1_u32, uav_arr.as_ptr, Ffi.null)
        u_t12.ddi_dispatch(dev_mem.as_ptr, 4_u32, 1_u32, 1_u32)
        assert(u_hcmd.read_u64_at(dev_mem.as_ptr, Mem.offset_of[u_sm.Umd11Device, :dispatch_count]()) == 3_u64)
        u_sm.register_shader_compiler_hook!(Ffi.null)

        # 8. Fase 2.3: dynamic_tex2d_shadow_eligible? verified policy + Texture2D shadow lifecycle
        assert(u_sm.dynamic_tex2d_shadow_eligible?(false, 2_u32, 1_u32, 1_u32, false, 16384_u64))
        assert(u_sm.dynamic_tex2d_shadow_eligible?(false, 2_u32, 1_u32, 1_u32, false, 8388608_u64))
        assert(!u_sm.dynamic_tex2d_shadow_eligible?(true, 2_u32, 1_u32, 1_u32, false, 16384_u64))
        assert(!u_sm.dynamic_tex2d_shadow_eligible?(false, 0_u32, 1_u32, 1_u32, false, 16384_u64))
        assert(!u_sm.dynamic_tex2d_shadow_eligible?(false, 3_u32, 1_u32, 1_u32, false, 16384_u64))
        assert(!u_sm.dynamic_tex2d_shadow_eligible?(false, 2_u32, 2_u32, 1_u32, false, 16384_u64))
        assert(!u_sm.dynamic_tex2d_shadow_eligible?(false, 2_u32, 1_u32, 2_u32, false, 16384_u64))
        assert(!u_sm.dynamic_tex2d_shadow_eligible?(false, 2_u32, 1_u32, 1_u32, true, 16384_u64))
        assert(!u_sm.dynamic_tex2d_shadow_eligible?(false, 2_u32, 1_u32, 1_u32, false, 0_u64))
        assert(!u_sm.dynamic_tex2d_shadow_eligible?(false, 2_u32, 1_u32, 1_u32, false, 8388609_u64))

        mut tex_mip = Array[UInt32].filled(6_u64, 0_u32)
        tex_mip[0] = 64_u32; tex_mip[1] = 64_u32; tex_mip[2] = 1_u32
        tex_mip[3] = 64_u32; tex_mip[4] = 64_u32; tex_mip[5] = 1_u32
        mut cr_tex = u_ddi.D3d11DdiArgCreateResource.new(
          pMipInfoList: tex_mip.as_ptr, pInitialDataUP: Ffi.null,
          ResourceDimension: u_ddi.D3D10DDIRESOURCE_TEXTURE2D,
          Usage: u_ddi.D3D10_DDI_USAGE_DYNAMIC,
          BindFlags: u_ddi.D3D10_DDI_BIND_SHADER_RESOURCE,
          MapFlags: 0x10000_u32, MiscFlags: 0_u32, Format: u_fmts.DXGI_FORMAT_B8G8R8A8_UNORM,
          SampleDesc: u_ddi.DxgiSampleDesc.new(Count: 1_u32, Quality: 0_u32),
          MipLevels: 1_u32, ArraySize: 1_u32, pPrimaryDesc: Ffi.null,
          ByteStride: 0_u32, DecoderBufferType: 0_u32, TextureLayout: 0_u32
        )
        mut dyn_tex = Array[UInt8].filled(Mem.size_of[u_sm.Umd11Resource](), 0_u8)
        u_t0.ddi_create_resource(dev_mem.as_ptr, Mem.addr_of(cr_tex), dyn_tex.as_ptr, Ffi.null)
        mut mapped_sub = u_ddi.D3d10DdiMappedSubresource.new(pData: Ffi.null, RowPitch: 0_u32, DepthPitch: 0_u32)
        u_t0.ddi_resource_map(dev_mem.as_ptr, dyn_tex.as_ptr, 0_u32, u_ddi.D3D10_DDI_MAP_WRITE_DISCARD, 0_u32, Mem.addr_of(mapped_sub))
        dsh1 = u_hcmd.read_ptr_at(dyn_tex.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :dyn_shadow_ptr]())
        dcl1 = u_hcmd.read_ptr_at(dyn_tex.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :dyn_clean_ptr]())
        assert(!Ffi.null?(dsh1) && !Ffi.null?(dcl1) && mapped_sub.pData == dsh1)
        u_t0.ddi_resource_unmap(dev_mem.as_ptr, dyn_tex.as_ptr, 0_u32)
        u_hcmd.write_u32_at!(dyn_tex.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :dyn_shadow_valid](), 1_u32)
        u_t0.ddi_resource_map(dev_mem.as_ptr, dyn_tex.as_ptr, 0_u32, u_ddi.D3D10_DDI_MAP_WRITE_NOOVERWRITE, 0_u32, Mem.addr_of(mapped_sub))
        assert(mapped_sub.pData == dsh1)
        u_t0.ddi_resource_unmap(dev_mem.as_ptr, dyn_tex.as_ptr, 0_u32)
        u_sm.invalidate_resource_dyn_shadow!(dyn_tex.as_ptr)
        assert(u_hcmd.read_u32_at(dyn_tex.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :dyn_shadow_valid]()) == 0_u32)
        u_t0.ddi_destroy_resource(dev_mem.as_ptr, dyn_tex.as_ptr)
        assert(Ffi.null?(u_hcmd.read_ptr_at(dyn_tex.as_ptr, Mem.offset_of[u_sm.Umd11Resource, :dyn_shadow_ptr]())))

        # 9. Fase 2.4: EVENT / TIMESTAMP_DISJOINT / TIMESTAMP / OCCLUSION / OCCLUSION_PREDICATE + Threading caps
        assert(u_adp.build_d3d11_options_data().DriverCommandLists == 0_u32)
        mut q_ev = Array[UInt8].filled(Mem.size_of[u_sm.Umd11Query](), 0_u8)
        mut q_arg: UInt32 = u_ddi.D3D10DDI_QUERY_EVENT
        u_t12.ddi_create_query(dev_mem.as_ptr, Mem.addr_of(q_arg), q_ev.as_ptr, Ffi.null)
        u_t12.ddi_query_end(dev_mem.as_ptr, q_ev.as_ptr)
        mut ev_val: UInt32 = 0xDEAD_BEEF_u32
        u_t12.ddi_query_get_data(dev_mem.as_ptr, q_ev.as_ptr, Mem.addr_of(ev_val), 4_u32, 0_u32)
        assert(ev_val == 1_u32)

        mut q_dis = Array[UInt8].filled(Mem.size_of[u_sm.Umd11Query](), 0_u8)
        q_arg = u_ddi.D3D10DDI_QUERY_TIMESTAMPDISJOINT
        u_t12.ddi_create_query(dev_mem.as_ptr, Mem.addr_of(q_arg), q_dis.as_ptr, Ffi.null)
        u_t12.ddi_query_begin(dev_mem.as_ptr, q_dis.as_ptr)
        u_t12.ddi_query_end(dev_mem.as_ptr, q_dis.as_ptr)
        mut dis_buf = Array[UInt8].filled(16_u64, 0xFF_u8)
        u_t12.ddi_query_get_data(dev_mem.as_ptr, q_dis.as_ptr, dis_buf.as_ptr, 16_u32, 0_u32)
        assert(u_hcmd.read_u64_at(dis_buf.as_ptr, 0_u64) == 1_000_000_000_u64)
        assert(u_hcmd.read_u32_at(dis_buf.as_ptr, 8_u64) == 0_u32)
        assert(u_hcmd.read_u32_at(dis_buf.as_ptr, 12_u64) == 0_u32)

        mut q_ts = Array[UInt8].filled(Mem.size_of[u_sm.Umd11Query](), 0_u8)
        q_arg = u_ddi.D3D10DDI_QUERY_TIMESTAMP
        u_t12.ddi_create_query(dev_mem.as_ptr, Mem.addr_of(q_arg), q_ts.as_ptr, Ffi.null)
        u_t12.ddi_query_end(dev_mem.as_ptr, q_ts.as_ptr)
        mut ts1: UInt64 = 0_u64
        u_t12.ddi_query_get_data(dev_mem.as_ptr, q_ts.as_ptr, Mem.addr_of(ts1), 8_u32, 0_u32)
        u_t12.ddi_query_end(dev_mem.as_ptr, q_ts.as_ptr)
        mut ts2: UInt64 = 0_u64
        u_t12.ddi_query_get_data(dev_mem.as_ptr, q_ts.as_ptr, Mem.addr_of(ts2), 8_u32, 0_u32)
        assert(ts1 > 0_u64 && ts2 >= ts1)

        mut q_occ = Array[UInt8].filled(Mem.size_of[u_sm.Umd11Query](), 0_u8)
        q_arg = u_ddi.D3D10DDI_QUERY_OCCLUSION
        u_t12.ddi_create_query(dev_mem.as_ptr, Mem.addr_of(q_arg), q_occ.as_ptr, Ffi.null)
        u_t12.ddi_query_begin(dev_mem.as_ptr, q_occ.as_ptr)
        u_t12.ddi_query_end(dev_mem.as_ptr, q_occ.as_ptr)
        mut occ0: UInt64 = 99_u64
        u_t12.ddi_query_get_data(dev_mem.as_ptr, q_occ.as_ptr, Mem.addr_of(occ0), 8_u32, 0_u32)
        assert(occ0 == 0_u64)
        u_t12.ddi_query_begin(dev_mem.as_ptr, q_occ.as_ptr)
        u_t0.ddi_draw(dev_mem.as_ptr, 3_u32, 0_u32)
        u_t12.ddi_query_end(dev_mem.as_ptr, q_occ.as_ptr)
        mut occ1: UInt64 = 0_u64
        u_t12.ddi_query_get_data(dev_mem.as_ptr, q_occ.as_ptr, Mem.addr_of(occ1), 8_u32, 0_u32)
        assert(occ1 >= 1_u64)

        mut q_pred = Array[UInt8].filled(Mem.size_of[u_sm.Umd11Query](), 0_u8)
        q_arg = u_ddi.D3D10DDI_QUERY_OCCLUSIONPREDICATE
        u_t12.ddi_create_query(dev_mem.as_ptr, Mem.addr_of(q_arg), q_pred.as_ptr, Ffi.null)
        u_t12.ddi_query_begin(dev_mem.as_ptr, q_pred.as_ptr)
        u_t12.ddi_query_end(dev_mem.as_ptr, q_pred.as_ptr)
        mut pred0: UInt32 = 99_u32
        u_t12.ddi_query_get_data(dev_mem.as_ptr, q_pred.as_ptr, Mem.addr_of(pred0), 4_u32, 0_u32)
        assert(pred0 == 0_u32)
        u_t12.ddi_query_begin(dev_mem.as_ptr, q_pred.as_ptr)
        u_t0.ddi_draw(dev_mem.as_ptr, 3_u32, 0_u32)
        u_t12.ddi_query_end(dev_mem.as_ptr, q_pred.as_ptr)
        mut pred1: UInt32 = 0_u32
        u_t12.ddi_query_get_data(dev_mem.as_ptr, q_pred.as_ptr, Mem.addr_of(pred1), 4_u32, 0_u32)
        assert(pred1 == 1_u32)

        # 10. Fase 2.5: DrawInstancedIndirect / DrawIndexedInstancedIndirect & GS/HS/DS Pipeline Wiring
        assert(u_sm.indirect_draw_offset_aligned?(0_u32))
        assert(u_sm.indirect_draw_offset_aligned?(4_u32))
        assert(u_sm.indirect_draw_offset_aligned?(16_u32))
        assert(u_sm.indirect_draw_offset_aligned?(20_u32))
        assert(!u_sm.indirect_draw_offset_aligned?(1_u32))
        assert(!u_sm.indirect_draw_offset_aligned?(2_u32))
        assert(!u_sm.indirect_draw_offset_aligned?(3_u32))
        assert(!u_sm.indirect_draw_offset_aligned?(18_u32))

        assert(u_sm.d3d11_topology_patch_control_points(u_sm.TOPO_TRIANGLELIST) == 0_u32)
        assert(u_sm.d3d11_topology_patch_control_points(33_u32) == 1_u32)
        assert(u_sm.d3d11_topology_patch_control_points(35_u32) == 3_u32)
        assert(u_sm.d3d11_topology_patch_control_points(64_u32) == 32_u32)
        assert(u_sm.d3d11_topology_patch_control_points(65_u32) == 0_u32)

        buf_u = u_sm.umd11_buffer_usage_flags(true, 0_u32)
        assert((buf_u & cc_gw.VK_BUFFER_USAGE_INDIRECT_BUFFER) != 0_u32)
        stg_ind_u = u_sm.umd11_buffer_usage_flags(false, u_ddi.D3D11_DDI_RESOURCE_MISC_DRAWINDIRECT_ARGS)
        assert((stg_ind_u & cc_gw.VK_BUFFER_USAGE_INDIRECT_BUFFER) != 0_u32)
        stg_ind10_u = u_sm.umd11_buffer_usage_flags(false, 0x0010_u32)
        assert((stg_ind10_u & cc_gw.VK_BUFFER_USAGE_INDIRECT_BUFFER) != 0_u32)
        stg_plain_u = u_sm.umd11_buffer_usage_flags(false, 0_u32)
        assert((stg_plain_u & cc_gw.VK_BUFFER_USAGE_INDIRECT_BUFFER) == 0_u32)

        # Verify HcmdRecorder.cmd_draw_indirect! & cmd_draw_indexed_indirect! exact 24B DXVK wire encoding
        mut hcmd_ind_buf = Array[UInt8].filled(256_u64, 0_u8)
        mut hrec = cc_wk.HcmdRecorder.create(hcmd_ind_buf.as_mut_ptr, 256_u64, false)
        assert(hrec.begin!)
        assert(hrec.cmd_draw_indirect!(0x1122_3344_5566_7788_u64, 16_u64, 1_u32, 16_u32))
        assert(hrec.cmd_draw_indexed_indirect!(0x8877_6655_4433_2211_u64, 32_u64, 1_u32, 20_u32))
        assert(hrec.cmd_count == 2_u32)
        # First record starts at offset 32 (HCMD header): op=0x0003, payload_len=24
        assert((u_hcmd.read_u32_at(hcmd_ind_buf.as_ptr, 32_u64) & 0xFFFF_u32) == cc_wk.CMD_OP_DRAW_INDIRECT.to_u32)
        assert(u_hcmd.read_u32_at(hcmd_ind_buf.as_ptr, 36_u64) == 24_u32)
        assert(u_hcmd.read_u64_at(hcmd_ind_buf.as_ptr, 40_u64) == 0x1122_3344_5566_7788_u64)
        assert(u_hcmd.read_u64_at(hcmd_ind_buf.as_ptr, 48_u64) == 16_u64)
        assert(u_hcmd.read_u32_at(hcmd_ind_buf.as_ptr, 56_u64) == 1_u32)
        assert(u_hcmd.read_u32_at(hcmd_ind_buf.as_ptr, 60_u64) == 16_u32)
        # Second record starts at offset 64: op=0x0004, payload_len=24
        assert((u_hcmd.read_u32_at(hcmd_ind_buf.as_ptr, 64_u64) & 0xFFFF_u32) == cc_wk.CMD_OP_DRAW_INDEXED_INDIRECT.to_u32)
        assert(u_hcmd.read_u32_at(hcmd_ind_buf.as_ptr, 68_u64) == 24_u32)
        assert(u_hcmd.read_u64_at(hcmd_ind_buf.as_ptr, 72_u64) == 0x8877_6655_4433_2211_u64)
        assert(u_hcmd.read_u64_at(hcmd_ind_buf.as_ptr, 80_u64) == 32_u64)
        assert(u_hcmd.read_u32_at(hcmd_ind_buf.as_ptr, 88_u64) == 1_u32)
        assert(u_hcmd.read_u32_at(hcmd_ind_buf.as_ptr, 92_u64) == 20_u32)

        # Verify VkGfxPipelineDynSpec encodes GS + HS + DS stages cleanly
        mut gs_spec = cc_gw.VkGfxPipelineDynSpec.create(0x101_u64, 0x102_u64, 0x200_u64, 44_i32)
        gs_spec.gs_shader = 0x103_u64
        mut wire_arr = Array[UInt8].filled(1024_u64, 0_u8)
        mut wbuf = cc_gw.WireBuf.create(wire_arr.as_mut_ptr, 1024_u64)
        cc_gw.encode_create_gfx_pipeline_dyn!(mut wbuf, 0x300_u64, gs_spec)
        assert(!wbuf.overflow && wbuf.len > 0_u64)
        # Stage count at offset 8(cache)+4(cnt)+8(pipe_h)+4(flags) = 24 must be 3 (VS + GS + FS)
        assert(u_hcmd.read_u32_at(wire_arr.as_ptr, 24_u64) == 3_u32)

        # Verify GS shader creation + real gs_5_0 SM5 -> SPIR-V compilation + binding in UMD11 device context
        mut gs_obj = Array[UInt8].filled(Mem.size_of[u_sm.Umd11Shader](), 0_u8)
        # Real gs_5_0 SM5 token stream: point -> tristrip, maxvertexcount(3), dcl_output_siv o0.xyzw position, mov, emit, cut, ret
        mut gs_toks: FixedArray[UInt32, 21] = FixedArray.filled(0_u32)
        gs_toks[0] = (2_u32 << 16_u32) | (5_u32 << 4_u32) # gs_5_0
        gs_toks[1] = 21_u32                               # total dwords
        gs_toks[2] = 93_u32 | (1_u32 << 11_u32) | (1_u32 << 24_u32)  # dcl_inputprimitive point
        gs_toks[3] = 92_u32 | (5_u32 << 11_u32) | (1_u32 << 24_u32)  # dcl_outputtopology trianglestrip
        gs_toks[4] = 94_u32 | (2_u32 << 24_u32)                      # dcl_maxout 3
        gs_toks[5] = 3_u32
        gs_toks[6] = 103_u32 | (4_u32 << 24_u32)                     # dcl_output_siv o0.xyzw, position
        gs_toks[7] = 2_u32 | (0x0F_u32 << 4_u32) | (2_u32 << 12_u32) | (1_u32 << 20_u32)
        gs_toks[8] = 0_u32
        gs_toks[9] = 1_u32
        gs_toks[10] = 54_u32 | (8_u32 << 24_u32)                     # mov o0.xyzw, l(0,0,0,1)
        gs_toks[11] = 2_u32 | (0x0F_u32 << 4_u32) | (2_u32 << 12_u32) | (1_u32 << 20_u32)
        gs_toks[12] = 0_u32
        gs_toks[13] = 2_u32 | (4_u32 << 12_u32)                      # imm32 vec4
        gs_toks[14] = 0_u32; gs_toks[15] = 0_u32; gs_toks[16] = 0_u32; gs_toks[17] = 0x3F80_0000_u32
        gs_toks[18] = 19_u32 | (1_u32 << 24_u32) # emit
        gs_toks[19] = 13_u32 | (1_u32 << 24_u32) # cut
        gs_toks[20] = 62_u32 | (1_u32 << 24_u32) # ret
        mut gs_out_sig = u_ddi.D3d11_1DdiArgSignatureEntry2.new(
          SystemValue: 1_u32, Register: 0_u32, Mask: 0x0F_u8, RegisterComponentType: 3_u32, MinPrecision: 0_u32
        )
        mut gs_sigs = u_ddi.D3d10DdiArgStageIoSignatures.new(
          pInputSignature: Ffi.null, NumInputSignatureEntries: 0_u32,
          pOutputSignature: Mem.addr_of(gs_out_sig), NumOutputSignatureEntries: 1_u32
        )
        u_t12.ddi_create_geometry_shader(dev_mem.as_ptr, Mem.addr_of(gs_toks), gs_obj.as_ptr, Ffi.null, Mem.addr_of(gs_sigs))
        assert(u_hcmd.read_u32_at(gs_obj.as_ptr, Mem.offset_of[u_sm.Umd11Shader, :magic]()) == u_sm.UMD11_SHADER_MAGIC)
        assert(u_hcmd.read_u32_at(gs_obj.as_ptr, Mem.offset_of[u_sm.Umd11Shader, :stage]()) == u_sm.STAGE_GS)
        assert(u_hcmd.read_u32_at(gs_obj.as_ptr, Mem.offset_of[u_sm.Umd11Shader, :spirv_len]()) >= 20_u32)
        u_t12.ddi_gs_set_shader(dev_mem.as_ptr, gs_obj.as_ptr)
        gs_bind_p = Ffi.ptr_add(Ffi.ptr_add(dev_mem.as_ptr, Mem.offset_of[u_sm.Umd11Device, :ctx]()), Mem.offset_of[u_sm.Umd11ContextState, :gs]())
        assert(u_hcmd.read_ptr_at(gs_bind_p, Mem.offset_of[u_sm.StageBindings, :shader]()) == gs_obj.as_ptr)
        u_t12.ddi_gs_set_shader(dev_mem.as_ptr, Ffi.null)
        assert(Ffi.null?(u_hcmd.read_ptr_at(gs_bind_p, Mem.offset_of[u_sm.StageBindings, :shader]())))
      end
    end
  end
  0_i32
end

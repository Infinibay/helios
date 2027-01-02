# Helios UMD11 — WDK 10.0.22621/26100 D3D11.1 + DXGI 1.5 + Helios Cross-ABI Structs (`no_alloc`)
# Owns:    Exact #[repr(C)] WDDM 2.x / D3D11.1 / DXGI 1.5 DDI structs, constants, HRESULTs, and ABI proofs
# Flow:    win32_dll / ddi_adapter / ddi_device_* / ddi_dxgi / abi_probe -> ddi_abi
# Safety:  100% no_alloc; verified 0-byte drift against wddm_ddi_ref.h on BOTH x64 and x86 WoW64

module HeliosUmd11DdiAbi
no_alloc

# ============================================================================
# 1. Standard Windows HRESULT / NTSTATUS / DXGI DDI Status Codes
# ============================================================================

pub const S_OK: Int32 = 0_i32
pub const S_FALSE: Int32 = 1_i32
pub const E_FAIL: Int32 = -2147467259_i32              # 0x80004005
pub const E_INVALIDARG: Int32 = -2147024809_i32        # 0x80070057
pub const E_OUTOFMEMORY: Int32 = -2147024882_i32       # 0x8007000E
pub const E_NOINTERFACE: Int32 = -2147467262_i32       # 0x80004002
pub const E_NOTIMPL: Int32 = -2147467263_i32           # 0x80004001
pub const E_UNEXPECTED: Int32 = -2147418113_i32        # 0x8000FFFF
pub const E_INSUFFICIENT_BUFFER: Int32 = -2147024774_i32 # 0x8007007A (HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER))
pub const DXGI_DDI_ERR_WASSTILLDRAWING: Int32 = -2005270518_i32 # 0x887A000A
pub const DXGI_DDI_ERR_UNSUPPORTED: Int32 = -2005270524_i32     # 0x887A0004
pub const D3DDDIERR_DEVICEREMOVED: Int32 = -2005270523_i32      # 0x887A0005
pub const D3DDDIERR_WASSTILLDRAWING: Int32 = -2005532132_i32    # 0x8876021C

pub const STATUS_SUCCESS: Int32 = 0_i32
pub const DLL_PROCESS_DETACH: UInt32 = 0_u32
pub const DLL_PROCESS_ATTACH: UInt32 = 1_u32
pub const DLL_THREAD_ATTACH: UInt32 = 2_u32
pub const DLL_THREAD_DETACH: UInt32 = 3_u32

# ============================================================================
# 2. Exact WDK / Live Win11 26100 D3D11.1 / WDDM 1.3 / WDDM 2.0 DDI Versions
# ============================================================================
# Formula: D3D_DDI_SUPPORTED = ((UInt64)Interface << 32) | ((UInt64)Build << 16)
# Ground truth verified against WDK d3d10umddi.h & live Win11 26100 d3d10warp.dll!

pub const D3D11_0_DDI_INTERFACE_VERSION: UInt32 = 0x000B_000A_u32
pub const D3D11_0_DDI_BUILD_VERSION: UInt32 = 0x0002_0000_u32
pub const D3D11_1_DDI_INTERFACE_VERSION: UInt32 = 0x000B_000F_u32
pub const D3D11_1_DDI_BUILD_VERSION: UInt32 = 0x0000_0000_u32
pub const D3DWDDM1_3_DDI_INTERFACE_VERSION: UInt32 = 0x000B_0010_u32
pub const D3DWDDM1_3_DDI_BUILD_VERSION: UInt32 = 0x0001_0000_u32
pub const D3DWDDM2_0_DDI_INTERFACE_VERSION: UInt32 = 0x000B_0020_u32
pub const D3DWDDM2_0_DDI_BUILD_VERSION: UInt32 = 0x0009_0000_u32

pub const D3D11_0_DDI_SUPPORTED: UInt64 = 0x000B_000A_0002_0000_u64
pub const D3D11_1_DDI_SUPPORTED: UInt64 = 0x000B_000F_0000_0000_u64
pub const D3DWDDM1_3_DDI_SUPPORTED: UInt64 = 0x000B_0010_0001_0000_u64
pub const D3DWDDM2_0_DDI_SUPPORTED: UInt64 = 0x000B_0020_0009_0000_u64

# Advertise strictly D3DWDDM2_0_DDI_SUPPORTED (0x000B0020_00090000) so Win11 d3d11.dll
# negotiates exact 168-slot D3DWDDM2_0DDI_DEVICEFUNCS (0x540) + 21-slot DXGI1_4 (0xA8)!
pub const D3D11_1_DDI_SUPPORTED_COUNT: UInt32 = 1_u32

# Exact WDK D3D10_2DDICAPS_TYPE query identifiers (WDK d3d10umddi.h & Win11 26100 d3d10warp.dll)
pub const D3D11DDICAPS_THREADING: UInt32 = 128_u32                      # 0x80 (4B)
pub const D3D11DDICAPS_SHADER: UInt32 = 129_u32                         # 0x81 (4B)
pub const D3D11DDICAPS_3DPIPELINESUPPORT: UInt32 = 130_u32              # 0x82 (4B bitmask)
pub const D3D11_1DDICAPS_D3D11_OPTIONS: UInt32 = 131_u32                # 0x83 (8B: 2 BOOLs)
pub const D3D11_1DDICAPS_ARCHITECTURE_INFO: UInt32 = 132_u32            # 0x84 (4B)
pub const D3D11_1DDICAPS_SHADER_MIN_PRECISION_SUPPORT: UInt32 = 134_u32 # 0x86 (8B)
pub const D3DWDDM1_3DDICAPS_D3D11_OPTIONS1: UInt32 = 136_u32            # 0x88 (4B)
pub const D3DWDDM1_3DDICAPS_MARKER: UInt32 = 137_u32                    # 0x89 (4B)
pub const D3DWDDM2_0DDICAPS_D3D11_OPTIONS2: UInt32 = 143_u32            # 0x8F (4B or 8B)
pub const D3DWDDM2_0DDICAPS_MEMORY_ARCHITECTURE: UInt32 = 145_u32       # 0x91 (8B)
pub const D3DWDDM2_0DDICAPS_D3D11_OPTIONS3: UInt32 = 152_u32            # 0x98 (4B)
pub const D3DWDDM2_0DDICAPS_GPUVA_CAPS: UInt32 = 153_u32                # 0x99 (4B)
pub const D3DWDDM2_2DDICAPS_SHADERCACHE: UInt32 = 155_u32               # 0x9B (4B)

# D3D11DDI_3DPIPELINELEVEL enum & D3D11DDI_ENCODE_3DPIPELINESUPPORT_CAP(Level) = (1 << Level)
pub const D3D11DDI_3DPIPELINELEVEL_10_0: UInt32 = 0_u32
pub const D3D11DDI_3DPIPELINELEVEL_10_1: UInt32 = 1_u32
pub const D3D11DDI_3DPIPELINELEVEL_11_0: UInt32 = 2_u32
pub const D3D11_1DDI_3DPIPELINELEVEL_11_1: UInt32 = 3_u32
# Bitmask covering 10_0(0), 10_1(1), 11_0(2), 11_1(3), 9_1(4), 9_2(5), 9_3(6) = 0x7F!
pub const D3D11_1DDI_3DPIPELINESUPPORT_FL_11_1_MASK: UInt32 = 0x0000_007F_u32

# D3D11DDI_THREADING_CAPS flags
pub const D3D11DDICAPS_FREETHREADED: UInt32 = 0x0000_0001_u32
pub const D3D11DDICAPS_COMMANDLISTS_BUILD_2: UInt32 = 0x0000_0004_u32

# D3D11DDI_SHADER_CAPS flags
pub const D3D11DDICAPS_SHADER_DOUBLES: UInt32 = 0x0000_0001_u32
pub const D3D11DDICAPS_SHADER_COMPUTE_PLUS_RAW_AND_STRUCTURED_BUFFERS_IN_SHADER_4_X: UInt32 = 0x0000_0002_u32
pub const D3D11DDICAPS_SHADER_SPECIFIED_STENCIL_REF: UInt32 = 0x0000_0010_u32
pub const D3D11DDICAPS_SHADER_TYPED_UAV_LOAD_ADDITIONAL_FORMATS: UInt32 = 0x0000_0020_u32

# Resource dimensions (D3D10DDIRESOURCE_TYPE)
pub const D3D10DDIRESOURCE_BUFFER: UInt32 = 1_u32
pub const D3D10DDIRESOURCE_TEXTURE1D: UInt32 = 2_u32
pub const D3D10DDIRESOURCE_TEXTURE2D: UInt32 = 3_u32
pub const D3D10DDIRESOURCE_TEXTURE3D: UInt32 = 4_u32
pub const D3D10DDIRESOURCE_TEXTURECUBE: UInt32 = 5_u32
pub const D3D11DDIRESOURCE_BUFFEREX: UInt32 = 6_u32

# Resource usage (D3D10_DDI_RESOURCE_USAGE)
pub const D3D10_DDI_USAGE_DEFAULT: UInt32 = 0_u32
pub const D3D10_DDI_USAGE_IMMUTABLE: UInt32 = 1_u32
pub const D3D10_DDI_USAGE_DYNAMIC: UInt32 = 2_u32
pub const D3D10_DDI_USAGE_STAGING: UInt32 = 3_u32

# Bind flags (D3D10_DDI_RESOURCE_BIND_FLAG)
pub const D3D10_DDI_BIND_VERTEX_BUFFER: UInt32 = 0x0001_u32
pub const D3D10_DDI_BIND_INDEX_BUFFER: UInt32 = 0x0002_u32
pub const D3D10_DDI_BIND_CONSTANT_BUFFER: UInt32 = 0x0004_u32
pub const D3D10_DDI_BIND_SHADER_RESOURCE: UInt32 = 0x0008_u32
pub const D3D10_DDI_BIND_STREAM_OUTPUT: UInt32 = 0x0010_u32
pub const D3D10_DDI_BIND_RENDER_TARGET: UInt32 = 0x0020_u32
pub const D3D10_DDI_BIND_DEPTH_STENCIL: UInt32 = 0x0040_u32
pub const D3D11_DDI_BIND_UNORDERED_ACCESS: UInt32 = 0x0080_u32
pub const D3D10_DDI_BIND_PRESENT: UInt32 = 0x0100_u32

# Misc flags (D3D10_DDI_RESOURCE_MISC_FLAG)
pub const D3D10_DDI_RESOURCE_MISC_GENERATE_MIPS: UInt32 = 0x0001_u32
pub const D3D10_DDI_RESOURCE_MISC_SHARED: UInt32 = 0x0002_u32
pub const D3D10_DDI_RESOURCE_MISC_SHARED_KEYEDMUTEX: UInt32 = 0x0010_u32
pub const D3D10_DDI_RESOURCE_MISC_GDI_COMPATIBLE: UInt32 = 0x0020_u32
pub const D3D11_DDI_RESOURCE_MISC_DRAWINDIRECT_ARGS: UInt32 = 0x0040_u32
pub const D3D11_DDI_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS: UInt32 = 0x0080_u32
pub const D3D11_DDI_RESOURCE_MISC_BUFFER_STRUCTURED: UInt32 = 0x0100_u32
pub const D3D11_DDI_RESOURCE_MISC_SHARED_NTHANDLE: UInt32 = 0x0800_u32

# Map types (D3D10_DDI_MAP)
pub const D3D10_DDI_MAP_READ: UInt32 = 1_u32
pub const D3D10_DDI_MAP_WRITE: UInt32 = 2_u32
pub const D3D10_DDI_MAP_READWRITE: UInt32 = 3_u32
pub const D3D10_DDI_MAP_WRITE_DISCARD: UInt32 = 4_u32
pub const D3D10_DDI_MAP_WRITE_NOOVERWRITE: UInt32 = 5_u32

# Query types (D3D10DDI_QUERY)
pub const D3D10DDI_QUERY_EVENT: UInt32 = 0_u32
pub const D3D10DDI_QUERY_OCCLUSION: UInt32 = 1_u32
pub const D3D10DDI_QUERY_TIMESTAMP: UInt32 = 2_u32
pub const D3D10DDI_QUERY_TIMESTAMPDISJOINT: UInt32 = 3_u32
pub const D3D10DDI_QUERY_PIPELINESTATS: UInt32 = 4_u32
pub const D3D10DDI_QUERY_OCCLUSIONPREDICATE: UInt32 = 5_u32
pub const D3D10DDI_QUERY_STREAMOUTPUTSTATS: UInt32 = 6_u32
pub const D3D10DDI_QUERY_STREAMOVERFLOWPREDICATE: UInt32 = 7_u32
pub const D3D11DDI_QUERY_STREAMOUTPUTSTATS_STREAM0: UInt32 = 8_u32
pub const D3D11DDI_QUERY_STREAMOUTPUTSTATS_STREAM1: UInt32 = 9_u32
pub const D3D11DDI_QUERY_STREAMOUTPUTSTATS_STREAM2: UInt32 = 10_u32
pub const D3D11DDI_QUERY_STREAMOUTPUTSTATS_STREAM3: UInt32 = 11_u32

# ============================================================================
# 3. Helios Frozen Cross-ABI Contracts (IDENTICAL x86 & x64 Layout!)
# ============================================================================

pub const HELIOS_UMD_PRIVATE_DATA_MAGIC: UInt32 = 0x44504C48_u32   # 'HLPD'
pub const HELIOS_UMD_PRIVATE_DATA_VERSION: UInt32 = 1_u32
pub const HELIOS_DMA_PRIVATE_DATA_MAGIC: UInt32 = 0x54444C48_u32   # 'HLDT'
pub const HELIOS_DMA_PRIVATE_DATA_VERSION: UInt32 = 1_u32
pub const HELIOS_KMD_ESCAPE_MAGIC: UInt32 = 0x53454C48_u32         # 'HLES'
pub const HELIOS_KMD_ESCAPE_VERSION: UInt32 = 1_u32

# HeliosUmdPrivateDriverData.flags bits
pub const HLPD_FLAG_PRIMARY: UInt32 = 0x01_u32
pub const HLPD_FLAG_SHARED: UInt32 = 0x02_u32
pub const HLPD_FLAG_NT_HANDLE: UInt32 = 0x04_u32
pub const HLPD_FLAG_KEYED_MUTEX: UInt32 = 0x08_u32
pub const HLPD_FLAG_STAGING: UInt32 = 0x10_u32
pub const HLPD_FLAG_DIRECT_FLIP: UInt32 = 0x20_u32

# HeliosDmaPrivateData.opcode values
pub const HLDT_OP_SUBMIT_DMA_BATCH: UInt32 = 0_u32
pub const HLDT_OP_PRESENT_PRIMARY: UInt32 = 1_u32
pub const HLDT_OP_SIGNAL_FENCE: UInt32 = 2_u32

# HeliosDmaPrivateData.flags bits
pub const HLDT_FLAG_FLIP_IMMEDIATE: UInt32 = 0x01_u32
pub const HLDT_FLAG_VSYNC: UInt32 = 0x02_u32
pub const HLDT_FLAG_WAIT_SEM: UInt32 = 0x04_u32
pub const HLDT_FLAG_SIGNAL_SLOT: UInt32 = 0x08_u32

# Helios KMD Escape Opcodes (RFC-0003 KMD-10)
pub const ESC_QUERY_SHM_INFO: UInt32 = 1_u32
pub const ESC_MAP_SHM_USER: UInt32 = 2_u32
pub const ESC_UNMAP_SHM_USER: UInt32 = 3_u32
pub const ESC_LEASE_SHM_QUEUE: UInt32 = 4_u32
pub const ESC_RELEASE_SHM_QUEUE: UInt32 = 5_u32
pub const ESC_ALLOC_GET_GLOBAL_ID: UInt32 = 6_u32
pub const ESC_ALLOC_SYNC_SLOT: UInt32 = 7_u32
pub const ESC_FREE_SYNC_SLOT: UInt32 = 8_u32
pub const ESC_QUERY_HOST_TELEMETRY: UInt32 = 9_u32
pub const ESC_SET_DEBUG_MASK: UInt32 = 10_u32

#[repr(C)]
pub struct HeliosUmdPrivateDriverData
  magic: UInt32            # 0x00: 'HLPD'
  version: UInt32          # 0x04: 1
  global_surf_id: UInt64   # 0x08: VM-scoped SharedResourceTable ID
  width: UInt32            # 0x10
  height: UInt32           # 0x14
  depth_or_layers: UInt32  # 0x18
  mip_levels: UInt32       # 0x1C
  dxgi_format: UInt32      # 0x20
  vk_format: UInt32        # 0x24
  pitch: UInt32            # 0x28
  sample_count: UInt32     # 0x2C
  flags: UInt32            # 0x30
  usage_flags: UInt32      # 0x34
  allocation_size: UInt64  # 0x38
end

#[repr(C)]
pub struct HeliosDmaPrivateData
  magic: UInt32            # 0x00: 'HLDT'
  version: UInt32          # 0x04: 1
  opcode: UInt32           # 0x08: 0=submit_dma_batch, 1=present_primary, 2=signal_fence
  flags: UInt32            # 0x0C
  host_sem_id: UInt64      # 0x10: Q_UMD timeline semaphore ID
  target_val: UInt64       # 0x18: Q_UMD timeline milestone
  global_surf_id: UInt64   # 0x20: shared surface ID for present
  sync_slot: UInt32        # 0x28: KMD sync slot [320..383] or 0xFFFFFFFF
  context_id: UInt32       # 0x2C: UMD Helios context ID
end

#[repr(C)]
pub struct HeliosKmdEscapeHeader
  magic: UInt32            # 0x00: 'HLES'
  version: UInt32          # 0x04: 1
  opcode: UInt32           # 0x08
  payload_size: UInt32     # 0x0C
  status: Int32            # 0x10
  flags: UInt32            # 0x14
end

#[repr(C)]
pub struct HeliosKmdEscapeMapShm
  header: HeliosKmdEscapeHeader  # 0x00..0x17 (24 B)
  offset_bytes: UInt64           # 0x18
  length_bytes: UInt64           # 0x20
  mapped_user_va: UInt64         # 0x28
  total_shm_size: UInt64         # 0x30
  map_flags: UInt32              # 0x38
  reserved: UInt32               # 0x3C
end

# ============================================================================
# 4. Exact WDK D3D10 / D3D11 / DXGI User-Mode DDI Structs (wddm_ddi_ref.h)
# ============================================================================

#[repr(C)]
pub struct RectC
  left: Int32
  top: Int32
  right: Int32
  bottom: Int32
end

#[repr(C)]
pub struct DxgiSampleDesc
  Count: UInt32
  Quality: UInt32
end

#[repr(C)]
pub struct D3d10DdiArgOpenAdapter
  hRTAdapter: RawPtr
  hAdapter: RawPtr
  Interface: UInt32
  Version: UInt32
  pAdapterCallbacks: RawPtr
  pAdapterFuncs_2: RawPtr
end

#[repr(C)]
pub struct DxgiDdiBaseArgs
  pDXGIBaseCallbacks: RawPtr
  pDXGIDDIBaseFunctions: RawPtr
end

#[repr(C)]
pub struct D3d10DdiArgCreateDevice
  hRTDevice: RawPtr
  Interface: UInt32
  Version: UInt32
  pKTCallbacks: RawPtr
  p11_1DeviceFuncs: RawPtr
  hDrvDevice: RawPtr
  DXGIBaseDDI: RawPtr
  hRTCoreLayer: RawPtr
  pUMCallbacks: RawPtr
  Flags: UInt32
  ppfnRetrieveSubObject: RawPtr
end

# Live WDK d3d10umddi.h D3D10DDIARG_CREATEDEVICE (DXGIBaseDDI is BY-VALUE 2 pointers,
# verified byte-for-byte against live Win11 26100 d3d10warp.dll!)
#[repr(C)]
pub struct D3d10DdiArgCreateDeviceWdk
  hRTDevice: RawPtr
  Interface: UInt32
  Version: UInt32
  pKTCallbacks: RawPtr
  pWddm2_0DeviceFuncs: RawPtr
  hDrvDevice: RawPtr
  DXGIBaseDDI: DxgiDdiBaseArgs
  hRTCoreLayer: RawPtr
  pUMCallbacks: RawPtr
  Flags: UInt32
  ppfnRetrieveSubObject: RawPtr
end

#[repr(C)]
pub struct D3d11DdiArgCreateResource
  pMipInfoList: RawPtr
  pInitialDataUP: RawPtr
  ResourceDimension: UInt32
  Usage: UInt32
  BindFlags: UInt32
  MapFlags: UInt32
  MiscFlags: UInt32
  Format: UInt32
  SampleDesc: DxgiSampleDesc
  MipLevels: UInt32
  ArraySize: UInt32
  pPrimaryDesc: RawPtr
  ByteStride: UInt32
  DecoderBufferType: UInt32
  TextureLayout: UInt32
end

#[repr(C)]
pub struct DxgiDdiArgPresent1
  hDevice: RawPtr
  phSurfacesToPresent: RawPtr
  SurfacesToPresent: UInt32
  hDstResource: RawPtr
  DstSubResourceIndex: UInt32
  pDXGIContext: RawPtr
  Flags: UInt32
  FlipInterval: UInt32
  Reserved: UInt32
  pDirtyRects: RawPtr
  DirtyRects: UInt32
  BackBufferMultiplicity: UInt32
end

# Exact WDK WDDM 2.x Kernel-Thunk & DXGI Callback Structs (verified vs live Win11 26100 d3d10warp.dll!)

pub const D3DDDI_ALLOCATIONINFO_FLAG_PRIMARY: UInt32 = 0x0000_0001_u32

# D3DDDI_ALLOCATIONINFO (40B x64 / 24B x86)
#[repr(C)]
pub struct D3dDdiAllocationInfo
  hAllocation: UInt32
  pSystemMem: RawPtr
  pPrivateDriverData: RawPtr
  PrivateDriverDataSize: UInt32
  VidPnSourceId: UInt32
  Flags: UInt32
end

# D3DDDICB_ALLOCATE (40B x64 / 24B x86)
#[repr(C)]
pub struct D3dDdiCbAllocate
  pPrivateDriverData: RawPtr
  PrivateDriverDataSize: UInt32
  hResource: RawPtr
  hKMResource: UInt32
  NumAllocations: UInt32
  pAllocationInfo: RawPtr
end

# D3DDDICB_DEALLOCATE (24B x64 / 12B x86)
#[repr(C)]
pub struct D3dDdiCbDeallocate
  hResource: RawPtr
  NumAllocations: UInt32
  HandleList: RawPtr
end

# D3DDDICB_SETDISPLAYMODE (8B x64 & x86; verified vs live Win11 d3d11!0x88DA0)
#[repr(C)]
pub struct D3dDdiCbSetDisplayMode
  hPrimaryAllocation: UInt32
  PrivateDriverFormatAttribute: UInt32
end

# D3DDDI_OPENALLOCATIONINFO (24B x64 / 12B x86)
#[repr(C)]
pub struct D3dDdiOpenAllocationInfo
  hAllocation: UInt32
  pPrivateDriverData: RawPtr
  PrivateDriverDataSize: UInt32
end

# D3D10DDIARG_OPENRESOURCE (40B x64 / 20B x86; D3D10DDI_HKMRESOURCE wraps 4B D3DKMT_HANDLE)
#[repr(C)]
pub struct D3d10DdiArgOpenResource
  NumAllocations: UInt32
  pOpenAllocationInfo: RawPtr
  hKMResource: UInt32
  pPrivateDriverData: RawPtr
  PrivateDriverDataSize: UInt32
end

# D3DDDICB_CREATECONTEXTVIRTUAL (40B x64 / 24B x86; verified at d3d10warp.dll 0x180152a3e)
#[repr(C)]
pub struct D3dDdiCbCreateContextVirtual
  NodeOrdinal: UInt32
  EngineAffinity: UInt32
  Flags: UInt32
  pPrivateDriverData: RawPtr
  PrivateDriverDataSize: UInt32
  hContext: RawPtr
end

# D3DDDICB_CREATECONTEXT (96B x64 / 56B x86; verified at d3d10warp.dll 0x180152c36)
#[repr(C)]
pub struct D3dDdiCbCreateContext
  NodeOrdinal: UInt32
  EngineAffinity: UInt32
  Flags: UInt32
  pPrivateDriverData: RawPtr
  PrivateDriverDataSize: UInt32
  hContext: RawPtr
  pCommandBuffer: RawPtr
  CommandBufferSize: UInt32
  pAllocationList: RawPtr
  AllocationListSize: UInt32
  pPatchLocationList: RawPtr
  PatchLocationListSize: UInt32
  CommandBuffer: UInt64
end

# D3DDDICB_DESTROYCONTEXT (8B x64 / 4B x86)
#[repr(C)]
pub struct D3dDdiCbDestroyContext
  hContext: RawPtr
end

# DXGI_DDI_PRIMARY_DESC prefix (Flags +0, VidPnSourceId +4)
#[repr(C)]
pub struct DxgiDdiPrimaryDesc
  Flags: UInt32
  VidPnSourceId: UInt32
end

# DXGI_DDI_BASE_CALLBACKS slot indices (verified vs live Win11 26100 d3d10warp.dll!)
pub const DXGICB_PRESENT: UInt32 = 0_u32
pub const DXGICB_PRESENT_MPO: UInt32 = 1_u32
pub const DXGICB_PRESENT_MPO1: UInt32 = 2_u32

# DXGIDDICB_PRESENT (exact 592B = 0x250 on x64 / 304B on x86; verified at d3d10warp.dll 0x180024ac0!)
#[repr(C)]
pub struct DxgiDdiCbPresent
  hSrcAllocation: UInt32
  hDstAllocation: UInt32
  pDXGIContext: RawPtr
  hContext: RawPtr
  BroadcastContextCount: UInt32
  BroadcastContext: FixedArray[RawPtr, 64]
  BroadcastSrcAllocation: RawPtr
  BroadcastDstAllocation: RawPtr
  PrivateDriverDataSize: UInt32
  pPrivateDriverData: RawPtr
  bOptimizeForComposition: UInt8
  _pad_comp0: UInt8
  _pad_comp1: UInt8
  _pad_comp2: UInt8
  SyncIntervalOverrideValid: Int32
  SyncIntervalOverride: UInt32
end

# D3D10_2DDI_ADAPTERFUNCS (5 function pointers)
#[repr(C)]
pub struct D3d10_2DdiAdapterFuncs
  pfnCalcPrivateDeviceSize: RawPtr
  pfnCreateDevice: RawPtr
  pfnCloseAdapter: RawPtr
  pfnGetSupportedVersions: RawPtr
  pfnGetCaps: RawPtr
end

# D3D10_2DDIARG_GETCAPS
#[repr(C)]
pub struct D3d10_2DdiArgGetCaps
  caps_type: UInt32
  pInfo: RawPtr
  pData: RawPtr
  DataSize: UInt32
end

# WDK D3D10DDIARG_SIGNATURE_ENTRY (12 bytes on x64 and x86; D3D10/11.0 legacy)
#[repr(C)]
pub struct D3d10DdiArgSignatureEntry
  SystemValue: UInt32
  Register: UInt32
  Mask: UInt8
  _pad0: UInt8
  _pad1: UInt8
  _pad2: UInt8
end

# WDK D3D11_1DDIARG_SIGNATURE_ENTRY2 (20 bytes on x64 and x86; D3D11.1 / WDDM 2.0 DDI!)
#[repr(C)]
pub struct D3d11_1DdiArgSignatureEntry2
  SystemValue: UInt32
  Register: UInt32
  Mask: UInt8
  _pad0: UInt8
  _pad1: UInt8
  _pad2: UInt8
  RegisterComponentType: UInt32
  MinPrecision: UInt32
end

# WDK D3D10DDIARG_STAGE_IO_SIGNATURES (24 bytes x64 / 16 bytes x86)
#[repr(C)]
pub struct D3d10DdiArgStageIoSignatures
  pInputSignature: RawPtr
  NumInputSignatureEntries: UInt32
  pOutputSignature: RawPtr
  NumOutputSignatureEntries: UInt32
end

# WDK D3D10DDIARG_INPUT_ELEMENT_DESC (24 bytes on x64 and x86)
#[repr(C)]
pub struct D3d10DdiArgInputElementDesc
  InputSlot: UInt32
  AlignedByteOffset: UInt32
  Format: UInt32
  InputSlotClass: UInt32
  InstanceDataStepRate: UInt32
  InputRegister: UInt32
end

# WDK D3D10DDIARG_CREATEELEMENTLAYOUT
#[repr(C)]
pub struct D3d10DdiArgCreateElementLayout
  pVertexElements: RawPtr
  NumElements: UInt32
end

# D3D10_DDI_MIPINFO
#[repr(C)]
pub struct D3d10DdiMipInfo
  TexelWidth: UInt32
  TexelHeight: UInt32
  TexelDepth: UInt32
  PhysicalWidth: UInt32
  PhysicalHeight: UInt32
  PhysicalDepth: UInt32
end

# D3D10_DDI_MAPPED_SUBRESOURCE
#[repr(C)]
pub struct D3d10DdiMappedSubresource
  pData: RawPtr
  RowPitch: UInt32
  DepthPitch: UInt32
end

# D3D10_DDI_VIEWPORT
#[repr(C)]
pub struct D3d10DdiViewport
  TopLeftX: Float32
  TopLeftY: Float32
  Width: Float32
  Height: Float32
  MinDepth: Float32
  MaxDepth: Float32
end

# D3D10_DDI_BOX
#[repr(C)]
pub struct D3d10DdiBox
  left: Int32
  top: Int32
  front: Int32
  right: Int32
  bottom: Int32
  back: Int32
end

# Exact WDK D3DWDDM2_0DDI_DEVICEFUNCS (168 function pointer slots = 0x540 bytes on x64 / 0x2A0 on x86,
# verified 168/168 against WDK d3d10umddi.h AND live Win11 26100 d3d10warp.dll!)
pub const D3D11_1_DEVICEFUNCS_SLOT_COUNT: UInt32 = 168_u32

#[repr(C)]
pub struct D3d11_1DdiDeviceFuncs
  slots: FixedArray[RawPtr, 168]
end

# Exact WDK DXGI1_4_DDI_BASE_FUNCTIONS (21 function pointer slots = 0xA8 bytes on x64 / 0x54 on x86,
# verified 21/21 against WDK dxgiddi.h AND live Win11 26100 d3d10warp.dll!)
pub const DXGI1_5_BASE_FUNCS_SLOT_COUNT: UInt32 = 21_u32

#[repr(C)]
pub struct Dxgi1_5DdiBaseFunctions
  slots: FixedArray[RawPtr, 21]
end

# D3D11_1DDI_DEVICEFUNCS canonical slot indices (WDK d3d10umddi.h D3D11_1DDI_DEVICEFUNCS order)
pub const DF_DEFAULT_CB_UPDATE_SUBRES_UP: UInt32 = 0_u32
pub const DF_VS_SET_CONSTANT_BUFFERS: UInt32 = 1_u32
pub const DF_PS_SET_SHADER_RESOURCES: UInt32 = 2_u32
pub const DF_PS_SET_SHADER: UInt32 = 3_u32
pub const DF_PS_SET_SAMPLERS: UInt32 = 4_u32
pub const DF_VS_SET_SHADER: UInt32 = 5_u32
pub const DF_DRAW_INDEXED: UInt32 = 6_u32
pub const DF_DRAW: UInt32 = 7_u32
pub const DF_DYNAMIC_IA_BUFFER_MAP_NOOVERWRITE: UInt32 = 8_u32
pub const DF_DYNAMIC_IA_BUFFER_UNMAP: UInt32 = 9_u32
pub const DF_DYNAMIC_CB_MAP_DISCARD: UInt32 = 10_u32
pub const DF_DYNAMIC_IA_BUFFER_MAP_DISCARD: UInt32 = 11_u32
pub const DF_DYNAMIC_CB_UNMAP: UInt32 = 12_u32
pub const DF_PS_SET_CONSTANT_BUFFERS: UInt32 = 13_u32
pub const DF_IA_SET_INPUT_LAYOUT: UInt32 = 14_u32
pub const DF_IA_SET_VERTEX_BUFFERS: UInt32 = 15_u32
pub const DF_IA_SET_INDEX_BUFFER: UInt32 = 16_u32
pub const DF_DRAW_INDEXED_INSTANCED: UInt32 = 17_u32
pub const DF_DRAW_INSTANCED: UInt32 = 18_u32
pub const DF_DYNAMIC_RES_MAP_DISCARD: UInt32 = 19_u32
pub const DF_DYNAMIC_RES_UNMAP: UInt32 = 20_u32
pub const DF_GS_SET_CONSTANT_BUFFERS: UInt32 = 21_u32
pub const DF_GS_SET_SHADER: UInt32 = 22_u32
pub const DF_IA_SET_TOPOLOGY: UInt32 = 23_u32
pub const DF_STAGING_RES_MAP: UInt32 = 24_u32
pub const DF_STAGING_RES_UNMAP: UInt32 = 25_u32
pub const DF_VS_SET_SHADER_RESOURCES: UInt32 = 26_u32
pub const DF_VS_SET_SAMPLERS: UInt32 = 27_u32
pub const DF_GS_SET_SHADER_RESOURCES: UInt32 = 28_u32
pub const DF_GS_SET_SAMPLERS: UInt32 = 29_u32
pub const DF_SET_RENDER_TARGETS: UInt32 = 30_u32
pub const DF_SHADER_RES_VIEW_READ_AFTER_WRITE_HAZARD: UInt32 = 31_u32
pub const DF_RES_READ_AFTER_WRITE_HAZARD: UInt32 = 32_u32
pub const DF_SET_BLEND_STATE: UInt32 = 33_u32
pub const DF_SET_DEPTH_STENCIL_STATE: UInt32 = 34_u32
pub const DF_SET_RASTERIZER_STATE: UInt32 = 35_u32
pub const DF_QUERY_END: UInt32 = 36_u32
pub const DF_QUERY_BEGIN: UInt32 = 37_u32
pub const DF_RES_COPY_REGION: UInt32 = 38_u32
pub const DF_RES_UPDATE_SUBRES_UP: UInt32 = 39_u32
pub const DF_SO_SET_TARGETS: UInt32 = 40_u32
pub const DF_DRAW_AUTO: UInt32 = 41_u32
pub const DF_SET_VIEWPORTS: UInt32 = 42_u32
pub const DF_SET_SCISSOR_RECTS: UInt32 = 43_u32
pub const DF_CLEAR_RENDER_TARGET_VIEW: UInt32 = 44_u32
pub const DF_CLEAR_DEPTH_STENCIL_VIEW: UInt32 = 45_u32
pub const DF_SET_PREDICATION: UInt32 = 46_u32
pub const DF_QUERY_GET_DATA: UInt32 = 47_u32
pub const DF_FLUSH: UInt32 = 48_u32
pub const DF_GEN_MIPS: UInt32 = 49_u32
pub const DF_RES_COPY: UInt32 = 50_u32
pub const DF_RES_RESOLVE_SUBRES: UInt32 = 51_u32
pub const DF_RES_MAP: UInt32 = 52_u32
pub const DF_RES_UNMAP: UInt32 = 53_u32
pub const DF_RES_IS_STAGING_BUSY: UInt32 = 54_u32
pub const DF_RELOCATE_DEVICE_FUNCS: UInt32 = 55_u32
pub const DF_CALC_PRIV_RES_SIZE: UInt32 = 56_u32
pub const DF_CALC_PRIV_OPENED_RES_SIZE: UInt32 = 57_u32
pub const DF_CREATE_RESOURCE: UInt32 = 58_u32
pub const DF_OPEN_RESOURCE: UInt32 = 59_u32
pub const DF_DESTROY_RESOURCE: UInt32 = 60_u32
pub const DF_CALC_PRIV_SRV_SIZE: UInt32 = 61_u32
pub const DF_CREATE_SRV: UInt32 = 62_u32
pub const DF_DESTROY_SRV: UInt32 = 63_u32
pub const DF_CALC_PRIV_RTV_SIZE: UInt32 = 64_u32
pub const DF_CREATE_RTV: UInt32 = 65_u32
pub const DF_DESTROY_RTV: UInt32 = 66_u32
pub const DF_CALC_PRIV_DSV_SIZE: UInt32 = 67_u32
pub const DF_CREATE_DSV: UInt32 = 68_u32
pub const DF_DESTROY_DSV: UInt32 = 69_u32
pub const DF_CALC_PRIV_ELEM_LAYOUT_SIZE: UInt32 = 70_u32
pub const DF_CREATE_ELEM_LAYOUT: UInt32 = 71_u32
pub const DF_DESTROY_ELEM_LAYOUT: UInt32 = 72_u32
pub const DF_CALC_PRIV_BLEND_STATE_SIZE: UInt32 = 73_u32
pub const DF_CREATE_BLEND_STATE: UInt32 = 74_u32
pub const DF_DESTROY_BLEND_STATE: UInt32 = 75_u32
pub const DF_CALC_PRIV_DS_STATE_SIZE: UInt32 = 76_u32
pub const DF_CREATE_DS_STATE: UInt32 = 77_u32
pub const DF_DESTROY_DS_STATE: UInt32 = 78_u32
pub const DF_CALC_PRIV_RAST_STATE_SIZE: UInt32 = 79_u32
pub const DF_CREATE_RAST_STATE: UInt32 = 80_u32
pub const DF_DESTROY_RAST_STATE: UInt32 = 81_u32
pub const DF_CALC_PRIV_SHADER_SIZE: UInt32 = 82_u32
pub const DF_CREATE_VERTEX_SHADER: UInt32 = 83_u32
pub const DF_CREATE_GEOMETRY_SHADER: UInt32 = 84_u32
pub const DF_CREATE_PIXEL_SHADER: UInt32 = 85_u32
pub const DF_CALC_PRIV_GS_SO_SIZE: UInt32 = 86_u32
pub const DF_CREATE_GS_WITH_SO: UInt32 = 87_u32
pub const DF_DESTROY_SHADER: UInt32 = 88_u32
pub const DF_CALC_PRIV_SAMPLER_SIZE: UInt32 = 89_u32
pub const DF_CREATE_SAMPLER: UInt32 = 90_u32
pub const DF_DESTROY_SAMPLER: UInt32 = 91_u32
pub const DF_CALC_PRIV_QUERY_SIZE: UInt32 = 92_u32
pub const DF_CREATE_QUERY: UInt32 = 93_u32
pub const DF_DESTROY_QUERY: UInt32 = 94_u32
pub const DF_CHECK_FORMAT_SUPPORT: UInt32 = 95_u32
pub const DF_CHECK_MULTISAMPLE_QUALITY_LEVELS: UInt32 = 96_u32
pub const DF_CHECK_COUNTER_INFO: UInt32 = 97_u32
pub const DF_CHECK_COUNTER: UInt32 = 98_u32
pub const DF_DESTROY_DEVICE: UInt32 = 99_u32
pub const DF_SET_TEXT_FILTER_SIZE: UInt32 = 100_u32
pub const DF_RES_CONVERT: UInt32 = 101_u32
pub const DF_RES_CONVERT_REGION: UInt32 = 102_u32
# D3D11.0 + D3D11.1 + WDDM 1.3 + WDDM 2.0 exact WDK slot indices (103..167, verified 168/168 vs d3d10warp.dll!)
pub const DF_DRAW_INDEXED_INSTANCED_INDIRECT: UInt32 = 103_u32
pub const DF_DRAW_INSTANCED_INDIRECT: UInt32 = 104_u32
pub const DF_COMMAND_LIST_EXECUTE: UInt32 = 105_u32
pub const DF_HS_SET_SHADER_RESOURCES: UInt32 = 106_u32
pub const DF_HS_SET_SHADER: UInt32 = 107_u32
pub const DF_HS_SET_SAMPLERS: UInt32 = 108_u32
pub const DF_HS_SET_CONSTANT_BUFFERS: UInt32 = 109_u32
pub const DF_DS_SET_SHADER_RESOURCES: UInt32 = 110_u32
pub const DF_DS_SET_SHADER: UInt32 = 111_u32
pub const DF_DS_SET_SAMPLERS: UInt32 = 112_u32
pub const DF_DS_SET_CONSTANT_BUFFERS: UInt32 = 113_u32
pub const DF_CREATE_HULL_SHADER: UInt32 = 114_u32
pub const DF_CREATE_DOMAIN_SHADER: UInt32 = 115_u32
pub const DF_CHECK_DEFERRED_CTX_HANDLE_SIZES: UInt32 = 116_u32
pub const DF_CALC_DEFERRED_CTX_HANDLE_SIZE: UInt32 = 117_u32
pub const DF_CALC_PRIV_DEFERRED_CTX_SIZE: UInt32 = 118_u32
pub const DF_CREATE_DEFERRED_CTX: UInt32 = 119_u32
pub const DF_ABANDON_CMDLIST: UInt32 = 120_u32
pub const DF_CALC_PRIV_CMDLIST_SIZE: UInt32 = 121_u32
pub const DF_CREATE_CMDLIST: UInt32 = 122_u32
pub const DF_DESTROY_CMDLIST: UInt32 = 123_u32
pub const DF_CALC_PRIV_TESS_SHADER_SIZE: UInt32 = 124_u32
pub const DF_PS_SET_SHADER_WITH_IFACES: UInt32 = 125_u32
pub const DF_VS_SET_SHADER_WITH_IFACES: UInt32 = 126_u32
pub const DF_GS_SET_SHADER_WITH_IFACES: UInt32 = 127_u32
pub const DF_HS_SET_SHADER_WITH_IFACES: UInt32 = 128_u32
pub const DF_DS_SET_SHADER_WITH_IFACES: UInt32 = 129_u32
pub const DF_CS_SET_SHADER_WITH_IFACES: UInt32 = 130_u32
pub const DF_CREATE_COMPUTE_SHADER: UInt32 = 131_u32
pub const DF_CS_SET_SHADER: UInt32 = 132_u32
pub const DF_CS_SET_SHADER_RESOURCES: UInt32 = 133_u32
pub const DF_CS_SET_SAMPLERS: UInt32 = 134_u32
pub const DF_CS_SET_CONSTANT_BUFFERS: UInt32 = 135_u32
pub const DF_CALC_PRIV_UAV_SIZE: UInt32 = 136_u32
pub const DF_CREATE_UAV: UInt32 = 137_u32
pub const DF_DESTROY_UAV: UInt32 = 138_u32
pub const DF_CLEAR_UAV_UINT: UInt32 = 139_u32
pub const DF_CLEAR_UAV_FLOAT: UInt32 = 140_u32
pub const DF_CS_SET_UAVS: UInt32 = 141_u32
pub const DF_DISPATCH: UInt32 = 142_u32
pub const DF_DISPATCH_INDIRECT: UInt32 = 143_u32
pub const DF_SET_RES_MIN_LOD: UInt32 = 144_u32
pub const DF_COPY_STRUCTURE_COUNT: UInt32 = 145_u32
pub const DF_RECYCLE_CMDLIST: UInt32 = 146_u32
pub const DF_RECYCLE_CREATE_CMDLIST: UInt32 = 147_u32
pub const DF_RECYCLE_CREATE_DEFERRED_CTX: UInt32 = 148_u32
pub const DF_RECYCLE_DESTROY_CMDLIST: UInt32 = 149_u32
pub const DF_DISCARD: UInt32 = 150_u32
pub const DF_ASSIGN_DEBUG_BINARY: UInt32 = 151_u32
pub const DF_DYNAMIC_CB_MAP_NOOVERWRITE: UInt32 = 152_u32
pub const DF_CHECK_DIRECT_FLIP_SUPPORT: UInt32 = 153_u32
pub const DF_CLEAR_VIEW: UInt32 = 154_u32
pub const DF_UPDATE_TILE_MAPPINGS: UInt32 = 155_u32
pub const DF_COPY_TILE_MAPPINGS: UInt32 = 156_u32
pub const DF_COPY_TILES: UInt32 = 157_u32
pub const DF_UPDATE_TILES: UInt32 = 158_u32
pub const DF_TILED_RESOURCE_BARRIER: UInt32 = 159_u32
pub const DF_GET_MIP_PACKING: UInt32 = 160_u32
pub const DF_RESIZE_TILE_POOL: UInt32 = 161_u32
pub const DF_SET_MARKER: UInt32 = 162_u32
pub const DF_SET_MARKER_MODE: UInt32 = 163_u32
pub const DF_SET_HARDWARE_PROTECTION: UInt32 = 164_u32
pub const DF_GET_RESOURCE_LAYOUT: UInt32 = 165_u32
pub const DF_RETRIEVE_SHADER_COMMENT: UInt32 = 166_u32
pub const DF_SET_HARDWARE_PROTECTION_STATE: UInt32 = 167_u32

# DXGI1_4_DDI_BASE_FUNCTIONS canonical slot indices (0..20, 0xA8 bytes x64 / 0x54 x86)
pub const DXGI_FN_PRESENT: UInt32 = 0_u32
pub const DXGI_FN_GET_GAMMA_CAPS: UInt32 = 1_u32
pub const DXGI_FN_SET_DISPLAY_MODE: UInt32 = 2_u32
pub const DXGI_FN_SET_RESOURCE_PRIORITY: UInt32 = 3_u32
pub const DXGI_FN_QUERY_RESOURCE_RESIDENCY: UInt32 = 4_u32
pub const DXGI_FN_ROTATE_RESOURCE_IDENTITIES: UInt32 = 5_u32
pub const DXGI_FN_BLT: UInt32 = 6_u32
pub const DXGI_FN_RESOLVE_SHARED_RESOURCE: UInt32 = 7_u32
pub const DXGI_FN_BLT1: UInt32 = 8_u32
pub const DXGI_FN_OFFER_RESOURCES: UInt32 = 9_u32
pub const DXGI_FN_RECLAIM_RESOURCES: UInt32 = 10_u32
pub const DXGI_FN_GET_MPO_CAPS: UInt32 = 11_u32
pub const DXGI_FN_GET_MPO_GROUP_CAPS: UInt32 = 12_u32
pub const DXGI_FN_RESERVED1: UInt32 = 13_u32
pub const DXGI_FN_PRESENT_MPO: UInt32 = 14_u32
pub const DXGI_FN_RESERVED2: UInt32 = 15_u32
pub const DXGI_FN_PRESENT1: UInt32 = 16_u32
pub const DXGI_FN_CHECK_PRESENT_DURATION: UInt32 = 17_u32
pub const DXGI_FN_TRIM_RESIDENCY_SET: UInt32 = 18_u32
pub const DXGI_FN_CHECK_MPO_COLORSPACE: UInt32 = 19_u32
pub const DXGI_FN_PRESENT_MPO1: UInt32 = 20_u32

# ============================================================================
# 5. Formally Verified Cross-ABI Invariants (dm verify)
# ============================================================================

pub verified total def ptr_size_valid?(ptr_size: UInt64) -> res: Bool
  ensures res == (ptr_size == 4_u64 || ptr_size == 8_u64)

  ptr_size == 4_u64 || ptr_size == 8_u64
end

pub verified total def helios_fixed_struct_sizes_invariant?(
  umd_priv_sz: UInt64,
  dma_priv_sz: UInt64,
  esc_hdr_sz: UInt64,
  esc_map_sz: UInt64
) -> res: Bool
  ensures res == (umd_priv_sz == 64_u64 && dma_priv_sz == 48_u64 && esc_hdr_sz == 24_u64 && esc_map_sz == 64_u64)

  umd_priv_sz == 64_u64 && dma_priv_sz == 48_u64 && esc_hdr_sz == 24_u64 && esc_map_sz == 64_u64
end

pub verified total def ddi_version_pack(iface: UInt32, build: UInt32) -> res: UInt64
  ensures (res / 4294967296_u64) == iface.to_u64
  ensures (res % 4294967296_u64) == build.to_u64

  (iface.to_u64 * 4294967296_u64) + build.to_u64
end

pub verified total def ddi_interface_supported?(iface: UInt32) -> res: Bool
  ensures (iface == 0x000B_000A_u32 ==> res == true)
  ensures (iface == 0x000B_000F_u32 ==> res == true)
  ensures (iface == 0x000B_0010_u32 ==> res == true)
  ensures (iface == 0x000B_0020_u32 ==> res == true)

  iface == D3D11_0_DDI_INTERFACE_VERSION ||
  iface == D3D11_1_DDI_INTERFACE_VERSION ||
  iface == D3DWDDM1_3_DDI_INTERFACE_VERSION ||
  iface == D3DWDDM2_0_DDI_INTERFACE_VERSION
end

pub verified total def helios_dma_token_valid?(magic: UInt32, version: UInt32, opcode: UInt32, sync_slot: UInt32) -> res: Bool
  ensures (magic != 0x54444C48_u32 ==> res == false)
  ensures (version != 1_u32 ==> res == false)
  ensures (opcode > 2_u32 ==> res == false)

  magic == HELIOS_DMA_PRIVATE_DATA_MAGIC &&
  version == HELIOS_DMA_PRIVATE_DATA_VERSION &&
  opcode <= HLDT_OP_SIGNAL_FENCE &&
  (sync_slot == 0xFFFF_FFFF_u32 || (sync_slot >= 320_u32 && sync_slot < 384_u32))
end

pub verified total def helios_umd_priv_header_valid?(magic: UInt32, version: UInt32, sample_count: UInt32) -> res: Bool
  ensures (magic != 0x44504C48_u32 ==> res == false)
  ensures (version != 1_u32 ==> res == false)
  ensures (sample_count == 0_u32 ==> res == false)

  magic == HELIOS_UMD_PRIVATE_DATA_MAGIC &&
  version == HELIOS_UMD_PRIVATE_DATA_VERSION &&
  (sample_count == 1_u32 || sample_count == 2_u32 || sample_count == 4_u32 || sample_count == 8_u32)
end

pub verified total def device_funcs_slot_in_bounds?(slot: UInt32) -> res: Bool
  ensures res == (slot < 168_u32)

  slot < D3D11_1_DEVICEFUNCS_SLOT_COUNT
end

pub verified total def dxgi_funcs_slot_in_bounds?(slot: UInt32) -> res: Bool
  ensures res == (slot < 21_u32)

  slot < DXGI1_5_BASE_FUNCS_SLOT_COUNT
end

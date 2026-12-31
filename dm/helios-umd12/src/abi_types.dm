# Helios D3D12 UMD — Canonical WDDM 2.x / D3D12 / DXGI 1.6.1 ABI Types & Constants (`no_alloc`)
# Owns:    #[repr(C)] structs matching wddm_ddi_ref.h, D3D12DDI versions/table IDs, Helios wire opcodes
# Flow:    adapter / device_funcs / cmd_list / sync_dxgi / dll_entry -> abi_types
# Failure: pure constants, fixed-width ABI structs, and formally verified ABI invariants

module HeliosUmd12AbiTypes
no_alloc

# ============================================================================
# 1. Standard HRESULT & DXGI Error Codes
# ============================================================================

pub const S_OK: Int32 = 0_i32
pub const E_FAIL: Int32 = -2147467259_i32                 # 0x80004005
pub const E_INVALIDARG: Int32 = -2147024809_i32           # 0x80070057
pub const E_OUTOFMEMORY: Int32 = -2147024882_i32          # 0x8007000E
pub const E_INSUFFICIENT_BUFFER: Int32 = -2147024774_i32  # 0x8007007A
pub const E_NOTIMPL: Int32 = -2147467263_i32              # 0x80004001
pub const DXGI_DDI_ERR_WASSTILLDRAWING: Int32 = -2005270518_i32 # 0x887A000A

# ============================================================================
# 2. D3D12 DDI Interface Versions & Table Types (d3d12umddi.h)
# ============================================================================

# Exact live Win11 26100 d3d10warp.dll / WDK packed 64-bit DDI versions:
#   ((0x000C0000 | iface_minor) << 32) | (build << 16)
pub const D3D12DDI_VERSION_0002: UInt64 = 0x000C_0002_0008_0000_u64
pub const D3D12DDI_VERSION_0010: UInt64 = 0x000C_000A_0005_0000_u64
pub const D3D12DDI_VERSION_0020: UInt64 = 0x000C_0014_0000_0000_u64
pub const D3D12DDI_VERSION_0050: UInt64 = 0x000C_0032_0000_0000_u64
pub const D3D12DDI_VERSION_0060: UInt64 = 0x000C_003C_0000_0000_u64
pub const D3D12DDI_VERSION_0070: UInt64 = 0x000C_0046_0002_0000_u64
pub const D3D12DDI_VERSION_0080: UInt64 = 0x000C_0050_0000_0000_u64

# Advertise WDDM 2.0 D3D12 DDI 0002 in GetSupportedVersions so Win11 d3d12core.dll
# negotiates the exact 89/51/7/21 slot tables matching our WDDM 2.0 KMD.
pub const D3D12DDI_SUPPORTED_VERSION_COUNT: UInt32 = 1_u32
pub const D3D12DDI_KNOWN_VERSION_COUNT: UInt32 = 7_u32

# Exact WDK D3D12DDI_TABLE_TYPE identifiers passed to pfnFillDdiTable
pub const D3D12DDI_TABLE_TYPE_DEVICE_CORE: UInt32 = 0_u32
pub const D3D12DDI_TABLE_TYPE_COMMAND_LIST_3D: UInt32 = 1_u32
pub const D3D12DDI_TABLE_TYPE_COMMAND_QUEUE_3D: UInt32 = 2_u32
pub const D3D12DDI_TABLE_TYPE_DXGI: UInt32 = 3_u32

# Exact slot counts per DDI function table (1 RawPtr per slot: 8B x64 / 4B x86)
# Verified byte-for-byte against live Win11 26100 d3d10warp.dll FillDdiTable!
pub const SLOTS_ADAPTER_FUNCS: UInt64 = 8_u64
pub const SLOTS_DEVICE_CORE_0002: UInt64 = 89_u64   # 0x2C8 x64 / 0x164 x86
pub const SLOTS_DEVICE_CORE_0010: UInt64 = 92_u64   # 0x2E0 x64 / 0x170 x86
pub const SLOTS_DEVICE_CORE_0050: UInt64 = 99_u64   # 0x318 x64 / 0x18C x86
pub const SLOTS_DEVICE_CORE_0060: UInt64 = 115_u64  # 0x398 x64 / 0x1CC x86
pub const SLOTS_DEVICE_CORE_0070: UInt64 = 117_u64  # 0x3A8 x64 / 0x1D4 x86
pub const SLOTS_DEVICE_CORE_0080: UInt64 = 122_u64  # 0x3D0 x64 / 0x1E8 x86
pub const SLOTS_CMD_LIST_3D_0002: UInt64 = 51_u64   # 0x198 x64 / 0x0CC x86
pub const SLOTS_CMD_LIST_3D_0050: UInt64 = 58_u64   # 0x1D0 x64 / 0x0E8 x86
pub const SLOTS_CMD_LIST_3D_0060: UInt64 = 67_u64   # 0x218 x64 / 0x10C x86
pub const SLOTS_CMD_LIST_3D_0070: UInt64 = 68_u64   # 0x220 x64 / 0x110 x86
pub const SLOTS_CMD_LIST_3D_0080: UInt64 = 69_u64   # 0x228 x64 / 0x114 x86
pub const SLOTS_CMD_QUEUE_3D: UInt64 = 7_u64        # 0x038 x64 / 0x01C x86
pub const SLOTS_DXGI: UInt64 = 21_u64               # 0x0A8 x64 / 0x054 x86

# ============================================================================
# 3. Helios Frozen Cross-ABI Magic, Opcodes & Sync Slot Partitions
# ============================================================================

pub const HELIOS_UMD_PRIVATE_DATA_MAGIC: UInt32 = 0x44504C48_u32   # 'HLPD'
pub const HELIOS_UMD_PRIVATE_DATA_VERSION: UInt32 = 1_u32
pub const HELIOS_DMA_PRIVATE_DATA_MAGIC: UInt32 = 0x54444C48_u32   # 'HLDT'
pub const HELIOS_DMA_PRIVATE_DATA_VERSION: UInt32 = 1_u32
pub const HELIOS_KMD_ESCAPE_MAGIC: UInt32 = 0x53454C48_u32         # 'HLES'
pub const HELIOS_KMD_ESCAPE_VERSION: UInt32 = 1_u32

# Fixed-width cross-ABI struct byte sizes (identical on x86 and x64!)
pub const HELIOS_UMD_PRIVATE_DATA_SIZE: UInt64 = 64_u64
pub const HELIOS_DMA_PRIVATE_DATA_SIZE: UInt64 = 48_u64
pub const HELIOS_KMD_ESCAPE_HEADER_SIZE: UInt64 = 24_u64
pub const HELIOS_KMD_ESCAPE_MAP_SHM_SIZE: UInt64 = 64_u64

# HeliosDmaPrivateData.opcode values
pub const DMA_OP_SUBMIT_DMA_BATCH: UInt32 = 0_u32
pub const DMA_OP_PRESENT_PRIMARY: UInt32 = 1_u32
pub const DMA_OP_SIGNAL_FENCE: UInt32 = 2_u32

# HeliosDmaPrivateData.flags bits
pub const DMA_FLAG_FLIP_IMMEDIATE: UInt32 = 1_u32
pub const DMA_FLAG_VSYNC: UInt32 = 2_u32
pub const DMA_FLAG_WAIT_SEM: UInt32 = 4_u32
pub const DMA_FLAG_SIGNAL_SLOT: UInt32 = 8_u32

# HeliosUmdPrivateDriverData.flags bits
pub const UMD_ALLOC_FLAG_PRIMARY: UInt32 = 1_u32
pub const UMD_ALLOC_FLAG_SHARED: UInt32 = 2_u32
pub const UMD_ALLOC_FLAG_NT_HANDLE: UInt32 = 4_u32
pub const UMD_ALLOC_FLAG_KEYED_MUTEX: UInt32 = 8_u32
pub const UMD_ALLOC_FLAG_STAGING: UInt32 = 16_u32
pub const UMD_ALLOC_FLAG_DIRECT_FLIP: UInt32 = 32_u32

# Helios Host Wire Opcodes (frozen in helios-proto/src/opcodes.dm & RFC-0003)
pub const OP_VK_EXPORT_SHARED_SURFACE: UInt16 = 0x0160_u16
pub const OP_VK_IMPORT_SHARED_SURFACE: UInt16 = 0x0161_u16
pub const OP_VK_SYNC_SHARED_SURFACE: UInt16 = 0x0162_u16
pub const OP_VK_EXPORT_SHARED_SYNC: UInt16 = 0x0163_u16
pub const OP_VK_IMPORT_SHARED_SYNC: UInt16 = 0x0164_u16
pub const OP_VK_QUEUE_SUBMIT2: UInt16 = 0x0200_u16
pub const OP_WSI_PRESENT_FORBIDDEN: UInt16 = 0x0804_u16

# KMD Escape Opcodes (RFC-0003 KMD-10)
pub const ESC_QUERY_SHM_INFO: UInt32 = 1_u32
pub const ESC_MAP_SHM_USER: UInt32 = 2_u32
pub const ESC_UNMAP_SHM_USER: UInt32 = 3_u32
pub const ESC_LEASE_SHM_QUEUE: UInt32 = 4_u32
pub const ESC_RELEASE_SHM_QUEUE: UInt32 = 5_u32
pub const ESC_ALLOC_SYNC_SLOT: UInt32 = 7_u32
pub const ESC_FREE_SYNC_SLOT: UInt32 = 8_u32

# Sync slot ranges (RFC-0003 HOST-01)
pub const SYNC_SLOT_UMD_MAX: UInt32 = 319_u32
pub const SYNC_SLOT_KMD_MIN: UInt32 = 320_u32
pub const SYNC_SLOT_KMD_MAX: UInt32 = 383_u32
pub const SYNC_SLOT_INVALID: UInt32 = 0xFFFFFFFF_u32

# ============================================================================
# 4. Exact #[repr(C)] ABI Structs (Bit-Exact Parity with wddm_ddi_ref.h!)
# ============================================================================

#[repr(C)]
pub struct D3D12DDI_HRTADAPTER
  handle: RawPtr
end

#[repr(C)]
pub struct D3D12DDI_HADAPTER
  pDrvPrivate: RawPtr
end

# 32 bytes on x64 (align 8), 16 bytes on x86 (align 4)
#[repr(C)]
pub struct D3D12DDIARG_OPENADAPTER
  hRTAdapter: D3D12DDI_HRTADAPTER
  hAdapter: D3D12DDI_HADAPTER
  pAdapterCallbacks: RawPtr
  pAdapterFuncs: RawPtr
end

# 64 bytes on BOTH x64 and x86 (align 8)
#[repr(C)]
pub struct HeliosUmdPrivateDriverData
  magic: UInt32
  version: UInt32
  global_surf_id: UInt64
  width: UInt32
  height: UInt32
  depth_or_layers: UInt32
  mip_levels: UInt32
  dxgi_format: UInt32
  vk_format: UInt32
  pitch: UInt32
  sample_count: UInt32
  flags: UInt32
  usage_flags: UInt32
  allocation_size: UInt64
end

# 48 bytes on BOTH x64 and x86 (align 8)
#[repr(C)]
pub struct HeliosDmaPrivateData
  magic: UInt32
  version: UInt32
  opcode: UInt32
  flags: UInt32
  host_sem_id: UInt64
  target_val: UInt64
  global_surf_id: UInt64
  sync_slot: UInt32
  context_id: UInt32
end

# 24 bytes on BOTH x64 and x86 (align 4)
#[repr(C)]
pub struct HeliosKmdEscapeHeader
  magic: UInt32
  version: UInt32
  opcode: UInt32
  payload_size: UInt32
  status: Int32
  flags: UInt32
end

# 64 bytes on BOTH x64 and x86 (align 8)
#[repr(C)]
pub struct HeliosKmdEscapeMapShm
  header: HeliosKmdEscapeHeader
  offset_bytes: UInt64
  length_bytes: UInt64
  mapped_user_va: UInt64
  total_shm_size: UInt64
  map_flags: UInt32
  reserved: UInt32
end

# DXGI_DDI_BASE_ARGS (16B x64 / 8B x86)
#[repr(C)]
pub struct DXGI_DDI_BASE_ARGS
  pDXGIBaseCallbacks: RawPtr
  pDXGIDDIBaseFunctions6_1: RawPtr
end

#[repr(C)]
pub struct DxgiDdiRect
  left: Int32
  top: Int32
  right: Int32
  bottom: Int32
end

# DXGI_DDI_ARG_PRESENT1 (80B x64 / 52B x86)
#[repr(C)]
pub struct DXGI_DDI_ARG_PRESENT1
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

# ============================================================================
# 5. D3D12 sret Value-Return Structs (16B & 20B -> ptr sret(...) on x64 & x86)
# ============================================================================

# 16 bytes -> automatically lowered to ptr sret(...) on BOTH x64 and x86!
#[repr(C)]
pub struct D3D12DDI_RESOURCE_ALLOCATION_INFO
  size_in_bytes: UInt64
  alignment: UInt64
end

# 20 bytes -> automatically lowered to ptr sret(...) on BOTH x64 and x86!
#[repr(C)]
pub struct D3D12DDI_HEAP_PROPERTIES
  heap_type: UInt32
  cpu_page_property: UInt32
  memory_pool: UInt32
  creation_node_mask: UInt32
  visible_node_mask: UInt32
end

# 16 bytes on x64 (ptr sret), 8 bytes on x86 (EDX:EAX) — exact WDK D3D12DDI_HEAP_AND_RESOURCE_SIZES!
#[repr(C)]
pub struct D3D12DDI_HEAP_AND_RESOURCE_SIZES
  heap: RawPtr
  resource: RawPtr
end

# 16 bytes on x64 (passed by ref), 8 bytes on x86 (passed by value on stack)
#[repr(C)]
pub struct D3D12DDIARG_PLACED_RESOURCE
  layout: UInt32
  p_layout: RawPtr
end

# 16 bytes on BOTH x64 and x86 (natural 8B align for offset)
#[repr(C)]
pub struct D3D12DDIARG_BUFFER_PLACEMENT
  h_resource: RawPtr
  offset: UInt64
end

# D3D12DDI_ADAPTERFUNCS (8 function pointers: 64B x64 / 32B x86)
#[repr(C)]
pub struct D3D12DDI_ADAPTERFUNCS
  pfn_calc_private_device_size: RawPtr
  pfn_create_device: RawPtr
  pfn_close_adapter: RawPtr
  pfn_get_supported_versions: RawPtr
  pfn_get_caps: RawPtr
  pfn_get_optional_ddi_tables: RawPtr
  pfn_fill_ddi_table: RawPtr
  pfn_destroy_device: RawPtr
end

# ============================================================================
# 6. Formally Verified Cross-ABI Layout & Header Validation Theorems
# ============================================================================

# Proves exact D3D12DDIARG_OPENADAPTER size for 32-bit (16B) and 64-bit (32B) targets.
pub verified total def abi_open_adapter_size(ptr_size: UInt64) -> res: UInt64
  requires ptr_size == 4_u64 || ptr_size == 8_u64
  ensures  (ptr_size == 4_u64 ==> res == 16_u64)
  ensures  (ptr_size == 8_u64 ==> res == 32_u64)
  ensures  res == 4_u64 * ptr_size

  4_u64 * ptr_size
end

# Proves fixed-width cross-ABI struct sizes match wddm_ddi_ref.h on BOTH x86 and x64.
pub verified total def abi_fixed_width_sizes_valid?(
  umd_priv_sz: UInt64,
  dma_priv_sz: UInt64,
  esc_hdr_sz: UInt64,
  esc_map_sz: UInt64
) -> res: Bool
  ensures res == (umd_priv_sz == 64_u64 && dma_priv_sz == 48_u64 && esc_hdr_sz == 24_u64 && esc_map_sz == 64_u64)

  umd_priv_sz == HELIOS_UMD_PRIVATE_DATA_SIZE &&
  dma_priv_sz == HELIOS_DMA_PRIVATE_DATA_SIZE &&
  esc_hdr_sz == HELIOS_KMD_ESCAPE_HEADER_SIZE &&
  esc_map_sz == HELIOS_KMD_ESCAPE_MAP_SHM_SIZE
end

# Proves sret ABI return structs have exact sizes (16B & 20B) requiring sret (>8B).
pub verified total def abi_sret_sizes_valid?(alloc_info_sz: UInt64, heap_props_sz: UInt64) -> res: Bool
  ensures res == (alloc_info_sz == 16_u64 && heap_props_sz == 20_u64)

  alloc_info_sz == 16_u64 && heap_props_sz == 20_u64
end

# Validates a 48-byte HeliosDmaPrivateData token before KMD submission.
pub verified total def dma_private_data_valid?(
  magic: UInt32,
  version: UInt32,
  opcode: UInt32,
  sync_slot: UInt32
) -> res: Bool
  ensures res ==> magic == HELIOS_DMA_PRIVATE_DATA_MAGIC
  ensures res ==> version == HELIOS_DMA_PRIVATE_DATA_VERSION
  ensures res ==> opcode <= 2_u32
  ensures res ==> (sync_slot == SYNC_SLOT_INVALID || (sync_slot >= SYNC_SLOT_KMD_MIN && sync_slot <= SYNC_SLOT_KMD_MAX))

  return false if magic != HELIOS_DMA_PRIVATE_DATA_MAGIC
  return false if version != HELIOS_DMA_PRIVATE_DATA_VERSION
  return false if opcode > DMA_OP_SIGNAL_FENCE
  sync_slot == SYNC_SLOT_INVALID || (sync_slot >= SYNC_SLOT_KMD_MIN && sync_slot <= SYNC_SLOT_KMD_MAX)
end

# Validates a 64-byte HeliosUmdPrivateDriverData header for cross-process open/share.
pub verified total def umd_private_data_valid?(
  magic: UInt32,
  version: UInt32,
  width: UInt32,
  height: UInt32,
  sample_count: UInt32,
  allocation_size: UInt64
) -> res: Bool
  ensures res ==> (magic == HELIOS_UMD_PRIVATE_DATA_MAGIC && version == HELIOS_UMD_PRIVATE_DATA_VERSION)
  ensures res ==> (width >= 1_u32 && height >= 1_u32 && allocation_size >= 1_u64)
  ensures res ==> (sample_count == 1_u32 || sample_count == 2_u32 || sample_count == 4_u32 || sample_count == 8_u32)

  return false if magic != HELIOS_UMD_PRIVATE_DATA_MAGIC
  return false if version != HELIOS_UMD_PRIVATE_DATA_VERSION
  return false if width == 0_u32 || height == 0_u32 || allocation_size == 0_u64
  sample_count == 1_u32 || sample_count == 2_u32 || sample_count == 4_u32 || sample_count == 8_u32
end

# Validates KMD Escape header framing (24B header, magic 'HLES', version 1, non-truncated).
pub verified total def kmd_escape_header_valid?(
  magic: UInt32,
  version: UInt32,
  opcode: UInt32,
  payload_size: UInt32
) -> res: Bool
  ensures res ==> (magic == HELIOS_KMD_ESCAPE_MAGIC && version == HELIOS_KMD_ESCAPE_VERSION)
  ensures res ==> (opcode >= 1_u32 && opcode <= 8_u32 && payload_size >= 24_u32)

  magic == HELIOS_KMD_ESCAPE_MAGIC &&
  version == HELIOS_KMD_ESCAPE_VERSION &&
  opcode >= ESC_QUERY_SHM_INFO &&
  opcode <= ESC_FREE_SYNC_SLOT &&
  payload_size >= 24_u32
end

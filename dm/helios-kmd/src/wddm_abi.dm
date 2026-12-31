# Helios KMD — Canonical WDDM 2.0/2.1 C-ABI Types, BAR2 Regs, SHM CL3 & Escape Contracts (`no_alloc`)
# Owns:    #[repr(C)] structs matching wddm_ddi_ref.h + WDK 10.0.22621/26100 dispmprt.h/d3dkmddi.h,
#          PCI 4859:0201 BAR2 register offsets, HostStatusBlock CL3 offsets, Escape protocol constants,
#          and formally verified ABI non-overlap proofs.
# Flow:    all helios-kmd modules & Layer B1 ABI parity tests -> wddm_abi
# Failure: pure constants, C-ABI layout definitions & verified geometry/bounds checks; never allocates

module HeliosKmdWddmAbi
no_alloc

# ============================================================================
# 1. WDDM Interface Versions, IOCTL Bootstrap & NTSTATUS Constants
# ============================================================================

pub const DXGKDDI_INTERFACE_VERSION_WIN8: UInt32    = 0x300E_u32
pub const DXGKDDI_INTERFACE_VERSION_WDDM1_3: UInt32 = 0x4002_u32
pub const DXGKDDI_INTERFACE_VERSION_WDDM2_0: UInt32 = 0x5023_u32
pub const DXGKDDI_INTERFACE_VERSION_WDDM2_1: UInt32 = 0x6003_u32

# WDDM DXGK_WDDMVERSION enum
pub const DXGKDDI_WDDMV1: UInt32   = 0x1000_u32
pub const DXGKDDI_WDDMV1_2: UInt32 = 0x1200_u32
pub const DXGKDDI_WDDMV1_3: UInt32 = 0x1300_u32
pub const DXGKDDI_WDDMV2_0: UInt32 = 0x2000_u32
pub const DXGKDDI_WDDMV2_1: UInt32 = 0x2100_u32

# Internal IOCTL sent to \Device\DxgKrnl by displib!DxgkInitialize:
# CTL_CODE(FILE_DEVICE_VIDEO [0x23], 0x0F, METHOD_NEITHER [3], FILE_ANY_ACCESS [0]) = 0x0023003F.
# Configurable constant (confirmed against Win11 dxgkrnl!DpiDispatchInternalIoctl;
# note KMDOD uses function 0x10 = 0x00230043).
pub const IOCTL_DXGKRNL_INITIALIZE: UInt32 = 0x0023003F_u32

# Core NTSTATUS Codes (signed 32-bit)
pub const STATUS_SUCCESS: Int32                            = 0_i32
pub const STATUS_PENDING: Int32                            = 0x00000103_i32
pub const STATUS_GRAPHICS_MODE_NOT_PINNED: Int32           = 0x401E0307_i32
pub const STATUS_GRAPHICS_DATASET_IS_EMPTY: Int32          = 0x401E034B_i32
pub const STATUS_GRAPHICS_NO_MORE_ELEMENTS: Int32          = 0x401E034C_i32
pub const STATUS_UNSUCCESSFUL: Int32                       = -1073741823_i32 # 0xC0000001
pub const STATUS_NOT_IMPLEMENTED: Int32                    = -1073741822_i32 # 0xC0000002
pub const STATUS_INVALID_PARAMETER: Int32                  = -1073741811_i32 # 0xC000000D
pub const STATUS_BUFFER_TOO_SMALL: Int32                   = -1073741789_i32 # 0xC0000023
pub const STATUS_ACCESS_DENIED: Int32                      = -1073741790_i32 # 0xC0000022
pub const STATUS_INSUFFICIENT_RESOURCES: Int32             = -1073741670_i32 # 0xC000009A
pub const STATUS_NOT_SUPPORTED: Int32                      = -1073741637_i32 # 0xC00000BB
pub const STATUS_IMAGE_ALREADY_LOADED: Int32               = -1073741554_i32 # 0xC000010E
pub const STATUS_GRAPHICS_INSUFFICIENT_DMA_BUFFER: Int32   = -1071775743_i32 # 0xC01E0001
pub const STATUS_MONITOR_NO_DESCRIPTOR: Int32              = -1071841279_i32 # 0xC01D0001
pub const STATUS_MONITOR_NO_MORE_DESCRIPTOR_DATA: Int32    = -1071841272_i32 # 0xC01D0008

pub verified total def nt_success?(st: Int32) -> res: Bool
  ensures res == (st >= 0_i32)

  st >= 0_i32
end

# ============================================================================
# 2. Pool Tags, PCI 4859:0201 BAR2 Layout & KMD MMIO Registers
# ============================================================================

pub const POOL_TAG_ADAPTER: UInt32 = 0x444B4C48_u32 # 'HLKD'
pub const POOL_TAG_DEVICE: UInt32  = 0x56444C48_u32 # 'HLDV'
pub const POOL_TAG_CONTEXT: UInt32 = 0x58434C48_u32 # 'HLCX'
pub const POOL_TAG_ALLOC: UInt32   = 0x4C414C48_u32 # 'HLAL'
pub const POOL_TAG_PTABLE: UInt32  = 0x54504C48_u32 # 'HLPT'

pub const NON_PAGED_POOL_NX: UInt32 = 512_u32
pub const POOL_FLAG_NON_PAGED: UInt64 = 0x0000000000000040_u64

# PCI Identity (Hyperion 4859:0201)
pub const HELIOS_PCI_VENDOR_ID: UInt16 = 0x4859_u16
pub const HELIOS_PCI_DEVICE_ID: UInt16 = 0x0201_u16
pub const HELIOS_GPU_MAGIC: UInt32     = 0x484C4750_u32 # "HLGP"
pub const HELIOS_GPU_VERSION: UInt32   = 0x0002_0000_u32

# BAR2 (64 KiB, page-isolated 4 KiB windows)
pub const BAR2_BOCHS_OFF: UInt64 = 0x0000_u64
pub const BAR2_BOCHS_END: UInt64 = 0x1000_u64
pub const BAR2_MSIX_OFF: UInt64  = 0x1000_u64
pub const BAR2_MSIX_END: UInt64  = 0x2000_u64
pub const BAR2_PBA_OFF: UInt64   = 0x2000_u64
pub const BAR2_PBA_END: UInt64   = 0x3000_u64
pub const BAR2_KMD_OFF: UInt64   = 0x3000_u64
pub const BAR2_KMD_END: UInt64   = 0x4000_u64
pub const BAR2_TOTAL_SIZE: UInt64 = 0x10000_u64

# BAR2 Bochs/EDID sub-offsets (0x0000..0x0FFF)
pub const BAR2_EDID_OFF: UInt64     = 0x0000_u64
pub const BAR2_EDID_MAX_LEN: UInt64 = 0x0400_u64
pub const BAR2_DISPI_OFF: UInt64    = 0x0500_u64

# BAR2 KMD MMIO Registers (0x3000..0x3FFF, matching hyperion/src/helios_gpu.dm)
pub const REG_MAGIC: UInt64            = 0x3000_u64
pub const REG_VERSION: UInt64          = 0x3004_u64
pub const REG_FEATURES: UInt64         = 0x3008_u64
pub const REG_IRQ_STATUS: UInt64       = 0x300C_u64
pub const REG_IRQ_MASK: UInt64         = 0x3010_u64
pub const REG_VSYNC_ENABLE: UInt64     = 0x3014_u64
pub const REG_VSYNC_PERIOD_NS: UInt64  = 0x3018_u64
pub const REG_VSYNC_SEQ_LO: UInt64     = 0x3020_u64
pub const REG_VSYNC_SEQ_HI: UInt64     = 0x3024_u64
pub const REG_VSYNC_TS_LO: UInt64      = 0x3028_u64
pub const REG_VSYNC_TS_HI: UInt64      = 0x302C_u64
pub const REG_SCANLINE: UInt64         = 0x3030_u64
pub const REG_DISPLAY_WIDTH: UInt64    = 0x3038_u64
pub const REG_DISPLAY_HEIGHT: UInt64   = 0x303C_u64
pub const REG_DISPLAY_HZ: UInt64       = 0x3040_u64
pub const REG_KMD_DOORBELL: UInt64     = 0x3100_u64
pub const REG_PRESENT_DOORBELL: UInt64 = 0x3108_u64
pub const REG_RESET_ENGINE: UInt64     = 0x3110_u64

# IRQ Bits & MSI-X Vector Numbers (0..3)
pub const HELIOS_IRQ_VSYNC: UInt32     = 1_u32
pub const HELIOS_IRQ_FENCE: UInt32     = 2_u32
pub const HELIOS_IRQ_RESIZE: UInt32    = 4_u32
pub const HELIOS_IRQ_ASYNC_ERR: UInt32 = 8_u32
pub const HELIOS_IRQ_ALL_MASK: UInt32  = 0x0F_u32

pub const HELIOS_VEC_VSYNC: UInt32     = 0_u32
pub const HELIOS_VEC_FENCE: UInt32     = 1_u32
pub const HELIOS_VEC_RESIZE: UInt32    = 2_u32
pub const HELIOS_VEC_ASYNC_ERR: UInt32 = 3_u32

# ============================================================================
# 3. Verified BAR2 & SHM CL3 ABI Non-Overlap Proofs (TST-01)
# ============================================================================

# Returns which BAR2 4 KiB window owns `off`:
# 0 = Bochs/EDID [0x0000..0x1000), 1 = MSI-X [0x1000..0x2000),
# 2 = PBA [0x2000..0x3000), 3 = KMD Regs [0x3000..0x4000), 4 = reserved/oob.
pub verified total def bar2_window_id(off: UInt64) -> res: UInt8
  ensures res <= 4_u8
  ensures (off < 0x1000_u64 ==> res == 0_u8)
  ensures (off >= 0x1000_u64 && off < 0x2000_u64 ==> res == 1_u8)
  ensures (off >= 0x2000_u64 && off < 0x3000_u64 ==> res == 2_u8)
  ensures (off >= 0x3000_u64 && off < 0x4000_u64 ==> res == 3_u8)
  ensures (off >= 0x4000_u64 ==> res == 4_u8)

  if off < BAR2_BOCHS_END
    0_u8
  elsif off < BAR2_MSIX_END
    1_u8
  elsif off < BAR2_PBA_END
    2_u8
  elsif off < BAR2_KMD_END
    3_u8
  else
    4_u8
  end
end

# Verifies that a KMD MMIO register access (off, width) stays strictly inside the
# KMD register page [0x3000..0x4000), is naturally aligned, and never touches MSI-X/PBA.
pub verified total def kmd_mmio_access_valid?(off: UInt64, width: UInt64) -> res: Bool
  ensures res ==> (bar2_window_id(off) == 3_u8 && (width == 4_u64 || width == 8_u64) && off + width <= 0x4000_u64 && (off % width) == 0_u64)
  ensures (off < 0x3000_u64 || off >= 0x4000_u64) ==> !res

  return false if width != 4_u64 && width != 8_u64
  return false if off < BAR2_KMD_OFF || off >= BAR2_KMD_END
  return false if off > BAR2_KMD_END - width
  (off % width) == 0_u64
end

# Verifies that two half-open byte ranges [a_off, a_off+a_len) and [b_off, b_off+b_len) are disjoint.
pub verified total def abi_ranges_disjoint?(a_off: UInt64, a_len: UInt64, b_off: UInt64, b_len: UInt64) -> res: Bool
  requires a_off <= UInt64::MAX - a_len
  requires b_off <= UInt64::MAX - b_len
  ensures  res == (a_off + a_len <= b_off || b_off + b_len <= a_off)

  (a_off + a_len <= b_off) || (b_off + b_len <= a_off)
end

# Proves CL3 WDDM KMD StatusBlock fields (0x10C0..0x1100) are strictly disjoint and inside CL3.
pub verified total def cl3_layout_non_overlapping? -> res: Bool
  ensures res == true

  c0 = abi_ranges_disjoint?(0x10C0_u64, 8_u64, 0x10C8_u64, 8_u64) # fence0 vs fence1
  c1 = abi_ranges_disjoint?(0x10C8_u64, 8_u64, 0x10D0_u64, 8_u64) # fence1 vs vsync_seq
  c2 = abi_ranges_disjoint?(0x10D0_u64, 8_u64, 0x10D8_u64, 4_u64) # vsync_seq vs irq_armed
  c3 = abi_ranges_disjoint?(0x10D8_u64, 4_u64, 0x10DC_u64, 4_u64) # irq_armed vs active_primary
  c4 = abi_ranges_disjoint?(0x10DC_u64, 4_u64, 0x10E0_u64, 8_u64) # active_primary vs present_id
  c5 = abi_ranges_disjoint?(0x10E0_u64, 8_u64, 0x10E8_u64, 24_u64) # present_id vs reserved
  c6 = (0x10E8_u64 + 24_u64 == 0x1100_u64)
  c0 && c1 && c2 && c3 && c4 && c5 && c6
end

# ============================================================================
# 4. Frozen Helios Cross-ABI Structs (BIT-EXACT with wddm_ddi_ref.h!)
# ============================================================================

pub const HELIOS_UMD_PRIVATE_DATA_MAGIC: UInt32   = 0x44504C48_u32 # 'HLPD'
pub const HELIOS_UMD_PRIVATE_DATA_VERSION: UInt32 = 1_u32

pub const HELIOS_ALLOC_FLAG_PRIMARY: UInt32     = 1_u32
pub const HELIOS_ALLOC_FLAG_SHARED: UInt32      = 2_u32
pub const HELIOS_ALLOC_FLAG_NT_HANDLE: UInt32   = 4_u32
pub const HELIOS_ALLOC_FLAG_KEYED_MUTEX: UInt32 = 8_u32
pub const HELIOS_ALLOC_FLAG_STAGING: UInt32     = 16_u32
pub const HELIOS_ALLOC_FLAG_DIRECT_FLIP: UInt32 = 32_u32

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

pub const HELIOS_DMA_PRIVATE_DATA_MAGIC: UInt32   = 0x54444C48_u32 # 'HLDT'
pub const HELIOS_DMA_PRIVATE_DATA_VERSION: UInt32 = 1_u32

pub const HELIOS_DMA_OP_SUBMIT_BATCH: UInt32     = 0_u32
pub const HELIOS_DMA_OP_PRESENT_PRIMARY: UInt32  = 1_u32
pub const HELIOS_DMA_OP_SIGNAL_FENCE: UInt32     = 2_u32

pub const HELIOS_DMA_FLAG_FLIP_IMMEDIATE: UInt32 = 1_u32
pub const HELIOS_DMA_FLAG_VSYNC: UInt32          = 2_u32
pub const HELIOS_DMA_FLAG_WAIT_SEM: UInt32       = 4_u32
pub const HELIOS_DMA_FLAG_SIGNAL_SLOT: UInt32    = 8_u32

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

pub const HELIOS_KMD_ESCAPE_MAGIC: UInt32   = 0x53454C48_u32 # 'HLES'
pub const HELIOS_KMD_ESCAPE_VERSION: UInt32 = 1_u32

# KMD Escape Opcodes (KMD-10)
pub const ESC_QUERY_SHM_INFO: UInt32      = 1_u32
pub const ESC_MAP_SHM_USER: UInt32        = 2_u32
pub const ESC_UNMAP_SHM_USER: UInt32      = 3_u32
pub const ESC_LEASE_SHM_QUEUE: UInt32     = 4_u32
pub const ESC_RELEASE_SHM_QUEUE: UInt32   = 5_u32
pub const ESC_ALLOC_GET_GLOBAL_ID: UInt32 = 6_u32
pub const ESC_ALLOC_SYNC_SLOT: UInt32     = 7_u32
pub const ESC_FREE_SYNC_SLOT: UInt32      = 8_u32
pub const ESC_QUERY_HOST_TELEMETRY: UInt32 = 9_u32
pub const ESC_SET_DEBUG_MASK: UInt32      = 10_u32

#[repr(C)]
pub struct HeliosKmdEscapeHeader
  magic: UInt32
  version: UInt32
  opcode: UInt32
  payload_size: UInt32
  status: Int32
  flags: UInt32
end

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

#[repr(C)]
pub struct HeliosKmdEscapeQueryShmInfo
  header: HeliosKmdEscapeHeader
  total_shm_size: UInt64
  queue_count: UInt32
  kmd_reserved_queues: UInt32
  coherent_heap_offset: UInt64
  coherent_heap_size: UInt64
  host_features: UInt64
end

#[repr(C)]
pub struct HeliosKmdEscapeLeaseQueue
  header: HeliosKmdEscapeHeader
  queue_id: UInt32
  queue_role: UInt32
  sync_slot_start: UInt16
  sync_slot_count: UInt16
  reserved0: UInt32
  session_epoch: UInt64
end

#[repr(C)]
pub struct HeliosKmdEscapeAllocGlobalId
  header: HeliosKmdEscapeHeader
  kmt_alloc_handle: UInt32
  reserved0: UInt32
  global_surf_id: UInt64
  allocation_size: UInt64
end

#[repr(C)]
pub struct HeliosKmdEscapeSyncSlot
  header: HeliosKmdEscapeHeader
  sync_slot: UInt32
  partition: UInt32
  initial_value: UInt64
end

#[repr(C)]
pub struct HeliosKmdEscapeTelemetry
  header: HeliosKmdEscapeHeader
  host_heartbeat_ns: UInt64
  vram_used_bytes: UInt64
  vram_hard_limit_bytes: UInt64
  kmd_fence_node0: UInt64
  kmd_fence_node1: UInt64
  kmd_vsync_seq: UInt64
  active_primary_surf_id: UInt32
  sticky_device_lost: UInt32
end

#[repr(C)]
pub struct HeliosKmdEscapeDebugMask
  header: HeliosKmdEscapeHeader
  debug_mask: UInt32
  prev_mask: UInt32
end

# Fixed-width Adapter Snapshot returned by DXGKQAITYPE_UMDRIVERPRIVATE (0)
#[repr(C)]
pub struct HeliosUmAdapterPrivate
  magic: UInt32
  version: UInt32
  total_shm_size: UInt64
  kmd_private_bytes: UInt64
  vram_budget_bytes: UInt64
  vendor_id: UInt32
  device_id: UInt32
  wddm_version: UInt32
  queue_count: UInt32
  features: UInt64
  preferred_width: UInt32
  preferred_height: UInt32
end

# ============================================================================
# 5. WDDM 2.0 / 2.1 Kernel-Mode Structs (BIT-EXACT with wddm_ddi_ref.h!)
# ============================================================================

#[repr(C)]
pub struct Luid
  low_part: UInt32
  high_part: Int32
end

#[repr(C)]
pub struct Rect
  left: Int32
  top: Int32
  right: Int32
  bottom: Int32
end

#[repr(C)]
pub struct Point
  x: Int32
  y: Int32
end

#[repr(C)]
pub struct UnicodeString
  length: UInt16
  maximum_length: UInt16
  _pad: UInt32
  buffer: RawPtr
end

#[repr(C)]
pub struct ObjectAttributes
  length: UInt32
  _pad0: UInt32
  root_directory: RawPtr
  object_name: RawPtr
  attributes: UInt32
  _pad1: UInt32
  security_descriptor: RawPtr
  security_quality_of_service: RawPtr
end

#[repr(C)]
pub struct IoStatusBlock
  status_or_ptr: UInt64
  information: UInt64
end

# Windows x64 KEVENT (24 B)
#[repr(C)]
pub struct KEvent
  raw: FixedArray[UInt64, 3]
end

# DXGK_SEGMENTFLAGS bit masks
pub const SEG_FLAG_APERTURE: UInt32             = 1_u32 << 0_u32
pub const SEG_FLAG_CPU_VISIBLE: UInt32          = 1_u32 << 2_u32
pub const SEG_FLAG_CACHE_COHERENT: UInt32       = 1_u32 << 4_u32
pub const SEG_FLAG_PRESERVED_STANDBY: UInt32    = 1_u32 << 7_u32
pub const SEG_FLAG_DIRECT_FLIP: UInt32          = 1_u32 << 10_u32
pub const SEG_FLAG_LOCAL_BUDGET: UInt32         = 1_u32 << 19_u32
pub const SEG_FLAG_NON_LOCAL_BUDGET: UInt32     = 1_u32 << 20_u32

#[repr(C)]
pub struct DXGK_CPUHOSTAPERTURE
  PhysicalAddress: UInt64
  SizeInPages: UInt32
end

#[repr(C)]
pub struct DXGK_SEGMENTDESCRIPTOR4
  Flags: UInt32
  BaseAddress: Int64
  Size: UInt64
  CommitLimit: UInt64
  SystemMemoryEndAddress: UInt64
  CpuHostAperture: DXGK_CPUHOSTAPERTURE
  NumInvalidMemoryRanges: UInt32
  VprRangeStartOffset: UInt64
  VprRangeSize: UInt64
  VprAlignment: UInt32
  NumVprSupported: UInt32
  VprReserveSize: UInt32
  NumUEFIFrameBufferRanges: UInt32
end

#[repr(C)]
pub struct DxgkQuerySegmentOut4
  nb_segment: UInt32
  _pad0: UInt32
  p_segment_descriptor: RawPtr
  paging_buffer_segment_id: UInt32
  paging_buffer_size: UInt32
  paging_buffer_private_data_size: UInt32
  _pad1: UInt32
  segment_descriptor_stride: UInt64
end

# DXGK_GPUMMUCAPS (24 B, exact match with wddm_ddi_ref.h)
pub const GPUMMU_READ_ONLY_SUPPORTED: UInt32         = 1_u32 << 0_u32
pub const GPUMMU_NO_EXECUTE_SUPPORTED: UInt32        = 1_u32 << 1_u32
pub const GPUMMU_ZERO_IN_PTE_SUPPORTED: UInt32       = 1_u32 << 2_u32
pub const GPUMMU_CACHE_COHERENT_SUPPORTED: UInt32    = 1_u32 << 4_u32
pub const GPUMMU_CACHED_PAGE_TABLES: UInt32          = 1_u32 << 12_u32

pub const DXGK_PAGETABLEUPDATE_CPU_VIRTUAL: UInt32   = 0_u32
pub const DXGK_PAGETABLEUPDATE_GPU_VIRTUAL: UInt32   = 1_u32
pub const DXGK_PAGETABLEUPDATE_GPU_PHYSICAL: UInt32  = 2_u32

#[repr(C)]
pub struct DXGK_GPUMMUCAPS
  Value: UInt32
  PageTableUpdateMode: UInt32
  VirtualAddressBitCount: UInt32
  LeafPageTableSizeFor64KPagesInBytes: UInt32
  PageTableLevelCount: UInt32
  LegacyBehaviors: UInt32
end

#[repr(C)]
pub struct DxgkQueryPageTableLevelDescIn
  level_index: UInt16
  physical_adapter_index: UInt16
end

#[repr(C)]
pub struct DxgkPageTableLevelDesc
  page_table_index_bit_count: UInt32
  page_table_segment_id: UInt32
  paging_process_page_table_segment_id: UInt32
  page_table_size_in_bytes: UInt32
  page_table_alignment_in_bytes: UInt32
end

# DXGKARG_SUBMITCOMMAND (96 B = 0x60, exact WDK x64 d3dkmddi.h layout)
#[repr(C)]
pub struct DXGKARG_SUBMITCOMMAND
  hDevice: RawPtr                                    # 0x00 (union hDevice / hContext)
  DmaBufferSegmentId: UInt32                         # 0x08 (+4B pad)
  DmaBufferPhysicalAddress: UInt64                   # 0x10
  DmaBufferSize: UInt32                              # 0x18
  DmaBufferSubmissionStartOffset: UInt32             # 0x1C
  DmaBufferSubmissionEndOffset: UInt32               # 0x20 (+4B pad)
  pDmaBufferPrivateData: RawPtr                      # 0x28
  DmaBufferPrivateDataSize: UInt32                   # 0x30
  DmaBufferPrivateDataSubmissionStartOffset: UInt32  # 0x34
  DmaBufferPrivateDataSubmissionEndOffset: UInt32    # 0x38
  SubmissionFenceId: UInt32                          # 0x3C
  VidPnSourceId: UInt32                              # 0x40
  FlipInterval: UInt32                               # 0x44
  Flags: UInt32                                      # 0x48
  EngineOrdinal: UInt32                              # 0x4C
  DmaBufferVirtualAddress: UInt64                    # 0x50
  NodeOrdinal: UInt32                                # 0x58 (+4B tail pad -> 0x60)
end

# DXGKARG_SUBMITCOMMANDVIRTUAL (64 B, exact match with wddm_ddi_ref.h)
#[repr(C)]
pub struct DXGKARG_SUBMITCOMMANDVIRTUAL
  hContext: RawPtr
  DmaBufferVirtualAddress: UInt64
  DmaBufferSize: UInt32
  pDmaBufferPrivateData: RawPtr
  DmaBufferPrivateDataSize: UInt32
  DmaBufferUmdPrivateDataSize: UInt32
  SubmissionFenceId: UInt32
  VidPnSourceId: UInt32
  FlipInterval: UInt32
  Flags: UInt32
  EngineOrdinal: UInt32
  NodeOrdinal: UInt32
end

# DXGKARG_SIGNALMONITOREDFENCE (80 B, exact match with wddm_ddi_ref.h)
#[repr(C)]
pub struct DXGKARG_SIGNALMONITOREDFENCE
  KernelSubmissionType: UInt32
  pDmaBuffer: RawPtr
  DmaBufferGpuVirtualAddress: UInt64
  DmaSize: UInt32
  pDmaBufferPrivateData: RawPtr
  DmaBufferPrivateDataSize: UInt32
  MultipassOffset: UInt32
  MonitoredFenceGpuVa: UInt64
  MonitoredFenceValue: UInt64
  MonitoredFenceCpuVa: RawPtr
  hHwQueue: RawPtr
end

# ============================================================================
# 6. WDDM 2.0 QueryAdapterInfo, Interrupt, Paging, Allocation & VidPN Constants
# ============================================================================

# DXGK_QUERYADAPTERINFOTYPE (d3dkmddi.h)
pub const DXGKQAITYPE_UMDRIVERPRIVATE: UInt32         = 0_u32
pub const DXGKQAITYPE_DRIVERCAPS: UInt32              = 1_u32
pub const DXGKQAITYPE_QUERYSEGMENT: UInt32            = 2_u32
pub const DXGKQAITYPE_UMDRIVERNAME: UInt32            = 2_u32 # disambiguated by OutputDataSize >= 524
pub const DXGKQAITYPE_QUERYSEGMENT2: UInt32           = 4_u32
pub const DXGKQAITYPE_QUERYSEGMENT3: UInt32           = 5_u32
pub const DXGKQAITYPE_NUMPOWERCOMPONENTS: UInt32      = 6_u32
pub const DXGKQAITYPE_POWERCOMPONENTINFO: UInt32      = 7_u32
pub const DXGKQAITYPE_UMOPENGLINFO: UInt32            = 7_u32 # disambiguated by OutputDataSize >= 528
pub const DXGKQAITYPE_PREFERREDGPUNODE: UInt32        = 8_u32
pub const DXGKQAITYPE_HISTORYBUFFERPRECISION: UInt32  = 10_u32
pub const DXGKQAITYPE_QUERYSEGMENT4: UInt32           = 11_u32
pub const DXGKQAITYPE_SEGMENTMEMORYSTATE: UInt32      = 12_u32
pub const DXGKQAITYPE_GPUMMUCAPS: UInt32              = 13_u32
pub const DXGKQAITYPE_PAGETABLELEVELDESC: UInt32      = 14_u32
pub const DXGKQAITYPE_PHYSICALADAPTERCAPS: UInt32     = 15_u32
pub const DXGKQAITYPE_MEMORYTRANSFERCAPS: UInt32      = 16_u32
pub const DXGKQAITYPE_NODEPERFDATA: UInt32            = 25_u32

# KMTUMDVERSION values inside D3DKMT_UMDFILENAMEINFO
pub const KMTUMDVERSION_DX9: UInt32  = 0_u32
pub const KMTUMDVERSION_DX10: UInt32 = 1_u32
pub const KMTUMDVERSION_DX11: UInt32 = 2_u32
pub const KMTUMDVERSION_DX12: UInt32 = 3_u32

# DXGK_INTERRUPT_TYPE
pub const DXGK_INTERRUPT_DMA_COMPLETED: UInt32            = 1_u32
pub const DXGK_INTERRUPT_DMA_PREEMPTED: UInt32            = 2_u32
pub const DXGK_INTERRUPT_CRTC_VSYNC: UInt32               = 3_u32
pub const DXGK_INTERRUPT_DMA_FAULTED: UInt32              = 4_u32
pub const DXGK_INTERRUPT_DISPLAYONLY_VSYNC: UInt32        = 5_u32
pub const DXGK_INTERRUPT_MONITORED_FENCE_SIGNALED: UInt32 = 11_u32

# DXGK_BUILDPAGINGBUFFER_OPERATION (d3dkmddi.h)
pub const DXGK_OPERATION_TRANSFER: UInt32              = 0_u32
pub const DXGK_OPERATION_FILL: UInt32                  = 1_u32
pub const DXGK_OPERATION_DISCARD_CONTENT: UInt32       = 2_u32
pub const DXGK_OPERATION_READ_PHYSICAL: UInt32         = 3_u32
pub const DXGK_OPERATION_WRITE_PHYSICAL: UInt32        = 4_u32
pub const DXGK_OPERATION_MAP_APERTURE_SEGMENT: UInt32  = 5_u32
pub const DXGK_OPERATION_UNMAP_APERTURE_SEGMENT: UInt32 = 6_u32
pub const DXGK_OPERATION_SPECIAL_LOCK_TRANSFER: UInt32 = 7_u32
pub const DXGK_OPERATION_VIRTUAL_TRANSFER: UInt32      = 8_u32
pub const DXGK_OPERATION_VIRTUAL_FILL: UInt32          = 9_u32
pub const DXGK_OPERATION_INIT_CONTEXT_RESOURCE: UInt32 = 10_u32
pub const DXGK_OPERATION_UPDATE_PAGE_TABLE: UInt32     = 11_u32
pub const DXGK_OPERATION_FLUSH_TLB: UInt32             = 12_u32
pub const DXGK_OPERATION_UPDATE_CONTEXT_ALLOCATION: UInt32 = 13_u32
pub const DXGK_OPERATION_COPY_PAGE_TABLE_ENTRIES: UInt32 = 14_u32
pub const DXGK_OPERATION_NOTIFY_RESIDENCY: UInt32      = 15_u32
pub const DXGK_OPERATION_SIGNAL_MONITORED_FENCE: UInt32 = 16_u32

# D3DKMDT_STANDARDALLOCATION_TYPE
pub const D3DKMDT_STANDARDALLOCATION_SHAREDPRIMARYSURFACE: UInt32 = 1_u32
pub const D3DKMDT_STANDARDALLOCATION_SHADOWSURFACE: UInt32        = 2_u32
pub const D3DKMDT_STANDARDALLOCATION_STAGINGSURFACE: UInt32       = 3_u32
pub const D3DKMDT_STANDARDALLOCATION_GDISURFACE: UInt32           = 4_u32

# D3DDDIFORMAT
pub const D3DDDIFMT_UNKNOWN: UInt32  = 0_u32
pub const D3DDDIFMT_A8R8G8B8: UInt32 = 21_u32
pub const D3DDDIFMT_X8R8G8B8: UInt32 = 22_u32
pub const D3DDDIFMT_A8B8G8R8: UInt32 = 32_u32
pub const D3DDDIFMT_X8B8G8R8: UInt32 = 33_u32

# DXGK_ENGINE_TYPE (GetNodeMetadata)
pub const DXGK_ENGINE_TYPE_OTHER: UInt32   = 0_u32
pub const DXGK_ENGINE_TYPE_3D: UInt32      = 1_u32
pub const DXGK_ENGINE_TYPE_COPY: UInt32    = 4_u32

# VidPN & Child Device constants (matching helios_wddm_types.h)
pub const DXGK_VIDPN_INTERFACE_VERSION_V1: UInt32      = 1_u32
pub const D3DKMDT_VSS_OTHER: UInt32                    = 255_u32
pub const D3DDDI_VSSLO_PROGRESSIVE: UInt32             = 1_u32
pub const D3DKMDT_RMT_GRAPHICS: UInt32                 = 1_u32
pub const D3DKMDT_CB_SRGB: UInt32                      = 2_u32
pub const D3DKMDT_PVAM_DIRECT: UInt32                  = 1_u32
pub const D3DKMDT_MP_PREFERRED: UInt32                 = 1_u32
pub const D3DKMDT_MP_NOTPREFERRED: UInt32              = 2_u32
pub const D3DKMDT_MCO_DRIVER: UInt32                   = 5_u32
pub const D3DKMDT_VPPI_PRIMARY: UInt32                 = 1_u32
pub const D3DKMDT_VPPS_IDENTITY: UInt32                = 1_u32
pub const D3DKMDT_VPPS_UNPINNED: UInt32                = 254_u32
pub const D3DKMDT_VPPR_IDENTITY: UInt32                = 1_u32
pub const D3DKMDT_VPPR_UNPINNED: UInt32                = 254_u32
pub const D3DKMDT_VPPC_GRAPHICS: UInt32                = 1_u32
pub const D3DKMDT_VPPMT_NOPROTECTION: UInt32           = 1_u32
pub const D3DDDI_GAMMARAMP_DEFAULT: UInt32             = 1_u32
pub const D3DKMDT_EPT_VIDPNSOURCE: UInt32              = 1_u32
pub const D3DKMDT_EPT_VIDPNTARGET: UInt32              = 2_u32
pub const D3DKMDT_EPT_SCALING: UInt32                  = 3_u32
pub const D3DKMDT_EPT_ROTATION: UInt32                 = 4_u32
pub const DXGK_CHILD_TYPE_VIDEO_OUTPUT: UInt32         = 1_u32
pub const D3DKMDT_VOT_DISPLAYPORT_EXTERNAL: Int32      = 10_i32
pub const D3DKMDT_MOA_NONE: UInt32                     = 1_u32
pub const HPD_AWARENESS_INTERRUPTIBLE: UInt32          = 4_u32
pub const CHILD_STATUS_CONNECTION: UInt32              = 1_u32
pub const CHILD_STATUS_ROTATION: UInt32                = 2_u32
pub const DXGK_PREEMPTION_DMA_BUFFER_BOUNDARY: UInt32  = 100_u32

# ============================================================================
# 7. DXGKRNL_INTERFACE & WDDM 2.0 DRIVER_INITIALIZATION_DATA (dispmprt.h)
# ============================================================================

# DXGKRNL_INTERFACE (matching helios_wddm.h verified offsets!)
#[repr(C)]
pub struct DxgkrnlInterface
  size: UInt32
  version: UInt32
  device_handle: RawPtr
  dxgk_cb_eval_acpi_method: RawPtr
  dxgk_cb_get_device_information: RawPtr
  dxgk_cb_indicate_child_status: RawPtr
  dxgk_cb_map_memory: RawPtr
  dxgk_cb_queue_dpc: RawPtr
  dxgk_cb_query_services: RawPtr
  dxgk_cb_read_device_space: RawPtr
  dxgk_cb_synchronize_execution: RawPtr
  dxgk_cb_unmap_memory: RawPtr
  dxgk_cb_write_device_space: RawPtr
  dxgk_cb_is_device_present: RawPtr
  dxgk_cb_get_handle_data: RawPtr
  dxgk_cb_get_handle_parent: RawPtr
  dxgk_cb_enum_handle_children: RawPtr
  dxgk_cb_notify_interrupt: RawPtr
  dxgk_cb_notify_dpc: RawPtr
  dxgk_cb_query_vidpn_interface: RawPtr
  dxgk_cb_query_monitor_interface: RawPtr
  dxgk_cb_get_capture_address: RawPtr
  dxgk_cb_log_etw_event: RawPtr
  dxgk_cb_exclude_adapter_access: RawPtr
  dxgk_cb_create_context_allocation: RawPtr
  dxgk_cb_destroy_context_allocation: RawPtr
  dxgk_cb_set_power_component_active: RawPtr
  dxgk_cb_set_power_component_idle: RawPtr
  dxgk_cb_acquire_post_display_ownership: RawPtr
  dxgk_cb_power_runtime_control_request: RawPtr
  dxgk_cb_set_power_component_latency: RawPtr
  dxgk_cb_set_power_component_residency: RawPtr
  dxgk_cb_complete_f_state_transition: RawPtr
  dxgk_cb_report_diagnostic: RawPtr
  dxgk_cb_invalidate_hw_context: RawPtr
  dxgk_cb_indicate_connector_change: RawPtr # 0x110
  dxgk_cb_reserved_118: RawPtr              # 0x118
  dxgk_cb_acquire_handle_data: RawPtr       # 0x120 (WDDM 2.0 mandatory replacement for DxgkCbGetHandleData!)
  dxgk_cb_release_handle_data: RawPtr       # 0x128 (WDDM 2.0 paired release for DxgkCbAcquireHandleData)
  dxgk_cb_report_chunk_info: RawPtr         # 0x130
  dxgk_cb_pin_frame_buffer_for_save: RawPtr
  dxgk_cb_unpin_frame_buffer_for_save: RawPtr
  dxgk_cb_map_frame_buffer_pointer: RawPtr
  dxgk_cb_unmap_frame_buffer_pointer: RawPtr
end

# Full WDDM 2.0 (DXGKDDI_INTERFACE_VERSION_WDDM2_0 = 0x5023) DRIVER_INITIALIZATION_DATA
# Exact WDK dispmprt.h slot order from WDDM 1.0 -> 1.1 -> 1.2 -> 1.3 -> 2.0!
#[repr(C)]
pub struct DriverInitializationData
  version: UInt32
  _pad_ver: UInt32
  # --- WDDM 1.0 (Vista) ---
  dxgk_ddi_add_device: RawPtr
  dxgk_ddi_start_device: RawPtr
  dxgk_ddi_stop_device: RawPtr
  dxgk_ddi_remove_device: RawPtr
  dxgk_ddi_dispatch_io_request: RawPtr
  dxgk_ddi_interrupt_routine: RawPtr
  dxgk_ddi_dpc_routine: RawPtr
  dxgk_ddi_query_child_relations: RawPtr
  dxgk_ddi_query_child_status: RawPtr
  dxgk_ddi_query_device_descriptor: RawPtr
  dxgk_ddi_set_power_state: RawPtr
  dxgk_ddi_notify_acpi_event: RawPtr
  dxgk_ddi_reset_device: RawPtr
  dxgk_ddi_unload: RawPtr
  dxgk_ddi_query_interface: RawPtr
  dxgk_ddi_control_etw_logging: RawPtr
  dxgk_ddi_query_adapter_info: RawPtr
  dxgk_ddi_create_device: RawPtr
  dxgk_ddi_create_allocation: RawPtr
  dxgk_ddi_destroy_allocation: RawPtr
  dxgk_ddi_describe_allocation: RawPtr
  dxgk_ddi_get_standard_allocation_driver_data: RawPtr
  dxgk_ddi_acquire_swizzling_range: RawPtr
  dxgk_ddi_release_swizzling_range: RawPtr
  dxgk_ddi_patch: RawPtr
  dxgk_ddi_submit_command: RawPtr
  dxgk_ddi_preempt_command: RawPtr
  dxgk_ddi_build_paging_buffer: RawPtr
  dxgk_ddi_set_palette: RawPtr
  dxgk_ddi_set_pointer_position: RawPtr
  dxgk_ddi_set_pointer_shape: RawPtr
  dxgk_ddi_reset_from_timeout: RawPtr
  dxgk_ddi_restart_from_timeout: RawPtr
  dxgk_ddi_escape: RawPtr
  dxgk_ddi_collect_dbg_info: RawPtr
  dxgk_ddi_query_current_fence: RawPtr
  dxgk_ddi_is_supported_vidpn: RawPtr
  dxgk_ddi_recommend_functional_vidpn: RawPtr
  dxgk_ddi_enum_vidpn_cofunc_modality: RawPtr
  dxgk_ddi_set_vidpn_source_address: RawPtr
  dxgk_ddi_set_vidpn_source_visibility: RawPtr
  dxgk_ddi_commit_vidpn: RawPtr
  dxgk_ddi_update_active_vidpn_present_path: RawPtr
  dxgk_ddi_recommend_monitor_modes: RawPtr
  dxgk_ddi_recommend_vidpn_topology: RawPtr
  dxgk_ddi_get_scan_line: RawPtr
  dxgk_ddi_stop_capture: RawPtr
  dxgk_ddi_control_interrupt: RawPtr
  dxgk_ddi_create_overlay: RawPtr
  dxgk_ddi_destroy_device: RawPtr
  dxgk_ddi_open_allocation: RawPtr
  dxgk_ddi_close_allocation: RawPtr
  dxgk_ddi_render: RawPtr
  dxgk_ddi_present: RawPtr
  dxgk_ddi_update_overlay: RawPtr
  dxgk_ddi_flip_overlay: RawPtr
  dxgk_ddi_destroy_overlay: RawPtr
  dxgk_ddi_create_context: RawPtr
  dxgk_ddi_destroy_context: RawPtr
  dxgk_ddi_link_device: RawPtr
  dxgk_ddi_set_display_private_driver_format: RawPtr
  # --- WDDM 1.1 -> 1.2 -> 1.3 -> 2.0 (Exact Win11 dxgkrnl.sys 0x5023 layout, total = 0x340 = 832 B) ---
  _reserved_wddm11_0: RawPtr                                    # 0x1F0
  _reserved_wddm11_1: RawPtr                                    # 0x1F8
  _reserved_wddm11_2: RawPtr                                    # 0x200
  _reserved_wddm11_3: RawPtr                                    # 0x208
  _reserved_wddm11_4: RawPtr                                    # 0x210
  _reserved_wddm11_5: RawPtr                                    # 0x218
  dxgk_ddi_render_km: RawPtr                                    # 0x220
  _reserved_wddm11_6: RawPtr                                    # 0x228
  dxgk_ddi_query_vidpn_hw_capability: RawPtr                    # 0x230
  dxgk_ddi_set_power_component_f_state: RawPtr                  # 0x238
  dxgk_ddi_query_dependent_engine_group: RawPtr                 # 0x240
  dxgk_ddi_query_engine_status: RawPtr                          # 0x248
  dxgk_ddi_reset_engine: RawPtr                                 # 0x250
  dxgk_ddi_stop_device_and_release_post_display_ownership: RawPtr # 0x258
  dxgk_ddi_system_display_enable: RawPtr                        # 0x260
  dxgk_ddi_system_display_write: RawPtr                         # 0x268
  dxgk_ddi_cancel_command: RawPtr                               # 0x270
  dxgk_ddi_get_child_container_id: RawPtr                       # 0x278
  dxgk_ddi_power_runtime_control_request: RawPtr                # 0x280
  dxgk_ddi_set_vidpn_source_address_with_multiplane_overlay: RawPtr # 0x288
  dxgk_ddi_notify_surprise_removal: RawPtr                      # 0x290
  dxgk_ddi_get_node_metadata: RawPtr                            # 0x298
  dxgk_ddi_set_power_p_state: RawPtr                            # 0x2A0
  dxgk_ddi_control_interrupt2: RawPtr                           # 0x2A8
  dxgk_ddi_check_multiplane_overlay_support: RawPtr             # 0x2B0
  dxgk_ddi_calibrate_gpu_clock: RawPtr                          # 0x2B8
  dxgk_ddi_format_history_buffer: RawPtr                        # 0x2C0
  dxgk_ddi_render_gdi: RawPtr                                   # 0x2C8
  dxgk_ddi_submit_command_virtual: RawPtr                       # 0x2D0
  dxgk_ddi_set_root_page_table: RawPtr                          # 0x2D8
  dxgk_ddi_get_root_page_table_size: RawPtr                     # 0x2E0
  dxgk_ddi_map_cpu_host_aperture: RawPtr                        # 0x2E8
  dxgk_ddi_unmap_cpu_host_aperture: RawPtr                      # 0x2F0
  dxgk_ddi_check_multiplane_overlay_support2: RawPtr            # 0x2F8
  dxgk_ddi_create_process: RawPtr                               # 0x300
  dxgk_ddi_destroy_process: RawPtr                              # 0x308
  dxgk_ddi_set_vidpn_source_address_with_multiplane_overlay2: RawPtr # 0x310
  _reserved_wddm20_0: RawPtr                                    # 0x318
  _reserved_wddm20_1: RawPtr                                    # 0x320
  dxgk_ddi_power_runtime_set_device_handle: RawPtr              # 0x328
  dxgk_ddi_set_stable_power_state: RawPtr                       # 0x330
  dxgk_ddi_set_video_protected_region: RawPtr                   # 0x338
end

# ============================================================================
# 8. Core WDDM Argument & VidPN Interface Structs (x64 ABI)
# ============================================================================

#[repr(C)]
pub struct DxgkDeviceInfo
  miniport_device_context: RawPtr
  physical_device_object: RawPtr
  device_registry_path: UnicodeString
  translated_resource_list: RawPtr
  system_memory_size: Int64
  highest_physical_address: Int64
  agp_aperture_base: Int64
  agp_aperture_size: UInt64
  docking_state: UInt32
  _pad: UInt32
end

#[repr(C)]
pub struct DxgkDisplayInformation
  width: UInt32
  height: UInt32
  pitch: UInt32
  color_format: UInt32
  physic_address: Int64
  target_id: UInt32
  acpi_id: UInt32
end

#[repr(C)]
pub struct DxgkQueryAdapterInfoArg
  query_type: UInt32
  _pad0: UInt32
  p_input_data: RawPtr
  input_data_size: UInt32
  _pad1: UInt32
  p_output_data: RawPtr
  output_data_size: UInt32
  _pad2: UInt32
end

#[repr(C)]
pub struct DxgkChildDescriptor
  child_device_type: UInt32
  interface_technology: Int32
  monitor_orientation_awareness: UInt32
  supports_sdtv_modes: UInt8
  _pad_cap: FixedArray[UInt8, 3]
  hpd_awareness: UInt32
  acpi_uid: UInt32
  child_uid: UInt32
end

#[repr(C)]
pub struct DxgkChildStatus
  status_type: UInt32
  child_uid: UInt32
  value: UInt32
end

#[repr(C)]
pub struct DxgkDeviceDescriptor
  descriptor_offset: UInt32
  descriptor_length: UInt32
  descriptor_buffer: RawPtr
end

#[repr(C)]
pub struct DxgkGetScanLineArg
  vidpn_target_id: UInt32
  in_vertical_blank: UInt8
  _pad: FixedArray[UInt8, 3]
  scan_line: UInt32
end

#[repr(C)]
pub struct DxgkEscapeArg
  h_device: RawPtr
  flags: UInt32
  _pad0: UInt32
  p_private_driver_data: RawPtr
  private_driver_data_size: UInt32
  _pad1: UInt32
  h_context: RawPtr
end

#[repr(C)]
pub struct DxgkVidPnInterface
  version: UInt32
  _pad: UInt32
  pfn_get_topology: RawPtr
  pfn_acquire_source_mode_set: RawPtr
  pfn_release_source_mode_set: RawPtr
  pfn_create_new_source_mode_set: RawPtr
  pfn_assign_source_mode_set: RawPtr
  pfn_assign_multisampling_method_set: RawPtr
  pfn_acquire_target_mode_set: RawPtr
  pfn_release_target_mode_set: RawPtr
  pfn_create_new_target_mode_set: RawPtr
  pfn_assign_target_mode_set: RawPtr
end

#[repr(C)]
pub struct DxgkVidPnTopologyInterface
  pfn_get_num_paths: RawPtr
  pfn_get_num_paths_from_source: RawPtr
  pfn_enum_path_targets_from_source: RawPtr
  pfn_get_path_source_from_target: RawPtr
  pfn_acquire_path_info: RawPtr
  pfn_acquire_first_path_info: RawPtr
  pfn_acquire_next_path_info: RawPtr
  pfn_update_path_support_info: RawPtr
  pfn_release_path_info: RawPtr
  pfn_create_new_path_info: RawPtr
  pfn_add_path: RawPtr
  pfn_remove_path: RawPtr
end

#[repr(C)]
pub struct DxgkVidPnModeSetInterface
  pfn_get_num_modes: RawPtr
  pfn_acquire_first_mode_info: RawPtr
  pfn_acquire_next_mode_info: RawPtr
  pfn_acquire_pinned_mode_info: RawPtr
  pfn_release_mode_info: RawPtr
  pfn_create_new_mode_info: RawPtr
  pfn_add_mode: RawPtr
  pfn_pin_mode: RawPtr
end

#[repr(C)]
pub struct DxgkMonitorModeSetInterface
  pfn_get_num_modes: RawPtr
  pfn_acquire_preferred_mode_info: RawPtr
  pfn_acquire_first_mode_info: RawPtr
  pfn_acquire_next_mode_info: RawPtr
  pfn_create_new_mode_info: RawPtr
  pfn_add_mode: RawPtr
  pfn_release_mode_info: RawPtr
end

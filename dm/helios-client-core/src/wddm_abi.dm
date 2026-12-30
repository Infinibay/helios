# Helios Client Core — Fixed-Width WDDM 2.x Cross-ABI Structs (`no_alloc`)
# Owns:    HeliosUmdPrivateDriverData (64B), HeliosDmaPrivateData (48B), HeliosKmdEscape* (24B/64B)
# Flow:    UMD11/OGL/UMD12 <-> dxgkrnl <-> helios_kmd.sys (bit-exact x86 == x64 C-ABI layout)
# Failure: validation helpers reject bad magics, versions, or out-of-range fields cleanly
# Debug:   0-byte parity verified via `Mem.offset_of` & `extract_c_abi.py --diff-dm-json` (x64+x86)

module HeliosClientWddmAbi
no_alloc

# ============================================================================
# 1. Canonical Cross-ABI Magics, Versions, Opcodes & Flags (RFC-0003 §1.2)
# ============================================================================

pub const HELIOS_UMD_PRIVATE_DATA_MAGIC: UInt32 = 0x4450_4C48_u32   # 'HLPD'
pub const HELIOS_UMD_PRIVATE_DATA_VERSION: UInt32 = 1_u32

pub const UMD_PRIV_FLAG_PRIMARY: UInt32 = 1_u32        # bit 0
pub const UMD_PRIV_FLAG_SHARED: UInt32 = 2_u32         # bit 1
pub const UMD_PRIV_FLAG_NT_HANDLE: UInt32 = 4_u32      # bit 2
pub const UMD_PRIV_FLAG_KEYED_MUTEX: UInt32 = 8_u32    # bit 3
pub const UMD_PRIV_FLAG_STAGING: UInt32 = 16_u32       # bit 4
pub const UMD_PRIV_FLAG_DIRECT_FLIP: UInt32 = 32_u32   # bit 5

pub const HELIOS_DMA_PRIVATE_DATA_MAGIC: UInt32 = 0x5444_4C48_u32   # 'HLDT'
pub const HELIOS_DMA_PRIVATE_DATA_VERSION: UInt32 = 1_u32

pub const DMA_OP_SUBMIT_DMA_BATCH: UInt32 = 0_u32
pub const DMA_OP_PRESENT_PRIMARY: UInt32 = 1_u32
pub const DMA_OP_SIGNAL_FENCE: UInt32 = 2_u32

pub const DMA_FLAG_FLIP_IMMEDIATE: UInt32 = 1_u32      # bit 0
pub const DMA_FLAG_VSYNC: UInt32 = 2_u32               # bit 1
pub const DMA_FLAG_WAIT_SEM: UInt32 = 4_u32            # bit 2
pub const DMA_FLAG_SIGNAL_SLOT: UInt32 = 8_u32         # bit 3

pub const DMA_SYNC_SLOT_NONE: UInt32 = 0xFFFF_FFFF_u32

pub const HELIOS_KMD_ESCAPE_MAGIC: UInt32 = 0x5345_4C48_u32         # 'HLES'
pub const HELIOS_KMD_ESCAPE_VERSION: UInt32 = 1_u32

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

pub const MAP_SHM_FLAG_READ_ONLY: UInt32 = 1_u32       # bit 0
pub const MAP_SHM_FLAG_WOW64_SUBRANGE: UInt32 = 2_u32  # bit 1

pub const WDDM_ABI_UMD_PRIV_SIZE: UInt64 = 64_u64
pub const WDDM_ABI_DMA_PRIV_SIZE: UInt64 = 48_u64
pub const WDDM_ABI_ESC_HDR_SIZE: UInt64 = 24_u64
pub const WDDM_ABI_ESC_MAP_SHM_SIZE: UInt64 = 64_u64
pub const WDDM_ABI_ESC_QUERY_SHM_SIZE: UInt64 = 64_u64
pub const WDDM_ABI_ESC_LEASE_QUEUE_SIZE: UInt64 = 48_u64
pub const WDDM_ABI_ESC_ALLOC_GLOBAL_ID_SIZE: UInt64 = 48_u64
pub const WDDM_ABI_ESC_SYNC_SLOT_SIZE: UInt64 = 40_u64

# ============================================================================
# 2. Frozen Cross-ABI Structs (Bit-Exact Identical on Win64 x64 & WoW64 x86)
# ============================================================================

# Matches `wddm_ddi_ref.h::HeliosUmdPrivateDriverData` (64 bytes, align 8).
#[repr(C)]
pub struct HeliosUmdPrivateDriverData
  magic: UInt32            # 0x00: 'HLPD'
  version: UInt32          # 0x04: 1
  global_surf_id: UInt64   # 0x08: VM-scoped SharedResourceTable ID (0 = standard/private)
  width: UInt32            # 0x10: width in pixels (or buffer byte length low)
  height: UInt32           # 0x14: height in pixels (1 for buffers)
  depth_or_layers: UInt32  # 0x18: depth (3D) or array layers
  mip_levels: UInt32       # 0x1C: mip level count
  dxgi_format: UInt32      # 0x20: DXGI_FORMAT
  vk_format: UInt32        # 0x24: translated VkFormat
  pitch: UInt32            # 0x28: row pitch in bytes (0 if tiled/opaque)
  sample_count: UInt32     # 0x2C: MSAA sample count (1, 2, 4, 8)
  flags: UInt32            # 0x30: UMD_PRIV_FLAG_*
  usage_flags: UInt32      # 0x34: bind/usage bitmask
  allocation_size: UInt64  # 0x38: allocation size in bytes
end

impl HeliosUmdPrivateDriverData
  pub def create(
    global_surf_id: UInt64,
    width: UInt32,
    height: UInt32,
    depth_or_layers: UInt32,
    mip_levels: UInt32,
    dxgi_format: UInt32,
    vk_format: UInt32,
    pitch: UInt32,
    sample_count: UInt32,
    flags: UInt32,
    usage_flags: UInt32,
    allocation_size: UInt64
  ) -> HeliosUmdPrivateDriverData
    HeliosUmdPrivateDriverData.new(
      magic: HELIOS_UMD_PRIVATE_DATA_MAGIC,
      version: HELIOS_UMD_PRIVATE_DATA_VERSION,
      global_surf_id: global_surf_id,
      width: width,
      height: height,
      depth_or_layers: depth_or_layers,
      mip_levels: mip_levels,
      dxgi_format: dxgi_format,
      vk_format: vk_format,
      pitch: pitch,
      sample_count: sample_count,
      flags: flags,
      usage_flags: usage_flags,
      allocation_size: allocation_size
    )
  end

  pub def valid? -> Bool
    @magic == HELIOS_UMD_PRIVATE_DATA_MAGIC && @version == HELIOS_UMD_PRIVATE_DATA_VERSION
  end
end

# Matches `wddm_ddi_ref.h::HeliosDmaPrivateData` (48 bytes, align 8).
#[repr(C)]
pub struct HeliosDmaPrivateData
  magic: UInt32           # 0x00: 'HLDT'
  version: UInt32         # 0x04: 1
  opcode: UInt32          # 0x08: DMA_OP_* (0=submit_dma_batch, 1=present_primary, 2=signal_fence)
  flags: UInt32           # 0x0C: DMA_FLAG_*
  host_sem_id: UInt64     # 0x10: host Vulkan timeline semaphore ID (Q_UMD barrier)
  target_val: UInt64      # 0x18: timeline milestone host waits for before KMD completion/present
  global_surf_id: UInt64  # 0x20: shared surface ID for scanout/present (0 otherwise)
  sync_slot: UInt32       # 0x28: KMD sync slot [320..383] or 0xFFFFFFFF
  context_id: UInt32      # 0x2C: UMD Helios context ID
end

impl HeliosDmaPrivateData
  pub def create(
    opcode: UInt32,
    flags: UInt32,
    host_sem_id: UInt64,
    target_val: UInt64,
    global_surf_id: UInt64,
    sync_slot: UInt32,
    context_id: UInt32
  ) -> HeliosDmaPrivateData
    HeliosDmaPrivateData.new(
      magic: HELIOS_DMA_PRIVATE_DATA_MAGIC,
      version: HELIOS_DMA_PRIVATE_DATA_VERSION,
      opcode: opcode,
      flags: flags,
      host_sem_id: host_sem_id,
      target_val: target_val,
      global_surf_id: global_surf_id,
      sync_slot: sync_slot,
      context_id: context_id
    )
  end

  pub def valid? -> Bool
    @magic == HELIOS_DMA_PRIVATE_DATA_MAGIC &&
      @version == HELIOS_DMA_PRIVATE_DATA_VERSION &&
      @opcode <= DMA_OP_SIGNAL_FENCE
  end
end

# Matches `wddm_ddi_ref.h::HeliosKmdEscapeHeader` (24 bytes, align 4).
#[repr(C)]
pub struct HeliosKmdEscapeHeader
  magic: UInt32         # 0x00: 'HLES'
  version: UInt32       # 0x04: 1
  opcode: UInt32        # 0x08: ESC_*
  payload_size: UInt32  # 0x0C: total struct size in bytes
  status: Int32         # 0x10: NTSTATUS written by KMD
  flags: UInt32         # 0x14: request/response flags
end

impl HeliosKmdEscapeHeader
  pub def create(opcode: UInt32, payload_size: UInt32, flags: UInt32) -> HeliosKmdEscapeHeader
    HeliosKmdEscapeHeader.new(
      magic: HELIOS_KMD_ESCAPE_MAGIC,
      version: HELIOS_KMD_ESCAPE_VERSION,
      opcode: opcode,
      payload_size: payload_size,
      status: 0_i32,
      flags: flags
    )
  end

  pub def valid? -> Bool
    @magic == HELIOS_KMD_ESCAPE_MAGIC && @version == HELIOS_KMD_ESCAPE_VERSION && @payload_size >= 24_u32
  end
end

# Matches `wddm_ddi_ref.h::HeliosKmdEscapeMapShm` (64 bytes, align 8).
#[repr(C)]
pub struct HeliosKmdEscapeMapShm
  header: HeliosKmdEscapeHeader  # 0x00..0x17 (24 B)
  offset_bytes: UInt64           # 0x18: page-aligned BAR4 SHM offset (in)
  length_bytes: UInt64           # 0x20: page-aligned view length (in)
  mapped_user_va: UInt64         # 0x28: mapped user VA widened to u64 for WoW64 parity (out)
  total_shm_size: UInt64         # 0x30: total BAR4 SHM byte size (out)
  map_flags: UInt32              # 0x38: MAP_SHM_FLAG_*
  reserved: UInt32               # 0x3C: must be 0
end

impl HeliosKmdEscapeMapShm
  pub def create_map(offset_bytes: UInt64, length_bytes: UInt64, map_flags: UInt32) -> HeliosKmdEscapeMapShm
    HeliosKmdEscapeMapShm.new(
      header: HeliosKmdEscapeHeader.create(ESC_MAP_SHM_USER, WDDM_ABI_ESC_MAP_SHM_SIZE.to_u32, 0_u32),
      offset_bytes: offset_bytes,
      length_bytes: length_bytes,
      mapped_user_va: 0_u64,
      total_shm_size: 0_u64,
      map_flags: map_flags,
      reserved: 0_u32
    )
  end

  pub def create_unmap(mapped_user_va: UInt64) -> HeliosKmdEscapeMapShm
    HeliosKmdEscapeMapShm.new(
      header: HeliosKmdEscapeHeader.create(ESC_UNMAP_SHM_USER, WDDM_ABI_ESC_MAP_SHM_SIZE.to_u32, 0_u32),
      offset_bytes: 0_u64,
      length_bytes: 0_u64,
      mapped_user_va: mapped_user_va,
      total_shm_size: 0_u64,
      map_flags: 0_u32,
      reserved: 0_u32
    )
  end
end

# Fixed-width KMD Escape payload for `ESC_QUERY_SHM_INFO` (64 bytes, align 8).
#[repr(C)]
pub struct HeliosKmdEscapeQueryShmInfo
  header: HeliosKmdEscapeHeader  # 0x00..0x17 (24 B)
  total_shm_size: UInt64         # 0x18: total BAR4 SHM size in bytes (out)
  queue_count: UInt32            # 0x20: total host SHM queues (out)
  kmd_reserved_queues: UInt32    # 0x24: number of leading queues reserved by KMD (out)
  coherent_heap_offset: UInt64   # 0x28: BAR4 offset of COHERENT_SHM heap (out)
  coherent_heap_size: UInt64     # 0x30: BAR4 size of COHERENT_SHM heap (out)
  host_features: UInt64          # 0x38: active feature bitmask (out)
end

impl HeliosKmdEscapeQueryShmInfo
  pub def create -> HeliosKmdEscapeQueryShmInfo
    HeliosKmdEscapeQueryShmInfo.new(
      header: HeliosKmdEscapeHeader.create(ESC_QUERY_SHM_INFO, WDDM_ABI_ESC_QUERY_SHM_SIZE.to_u32, 0_u32),
      total_shm_size: 0_u64,
      queue_count: 0_u32,
      kmd_reserved_queues: 0_u32,
      coherent_heap_offset: 0_u64,
      coherent_heap_size: 0_u64,
      host_features: 0_u64
    )
  end
end

# Fixed-width KMD Escape payload for `ESC_LEASE_SHM_QUEUE` / `ESC_RELEASE_SHM_QUEUE` (48 bytes, align 8).
#[repr(C)]
pub struct HeliosKmdEscapeLeaseQueue
  header: HeliosKmdEscapeHeader  # 0x00..0x17 (24 B)
  queue_id: UInt32               # 0x18: leased queue ID (out on lease, in on release)
  queue_role: UInt32             # 0x1C: requested role (0=general, 1=transfer)
  sync_slot_start: UInt16        # 0x20: optional assigned UMD sync slot start (out)
  sync_slot_count: UInt16        # 0x22: optional assigned UMD sync slot count (out)
  reserved0: UInt32              # 0x24: 0
  session_epoch: UInt64          # 0x28: superblock session epoch at lease time (out)
end

impl HeliosKmdEscapeLeaseQueue
  pub def create_lease(queue_role: UInt32) -> HeliosKmdEscapeLeaseQueue
    HeliosKmdEscapeLeaseQueue.new(
      header: HeliosKmdEscapeHeader.create(ESC_LEASE_SHM_QUEUE, WDDM_ABI_ESC_LEASE_QUEUE_SIZE.to_u32, 0_u32),
      queue_id: 0_u32,
      queue_role: queue_role,
      sync_slot_start: 0_u16,
      sync_slot_count: 0_u16,
      reserved0: 0_u32,
      session_epoch: 0_u64
    )
  end

  pub def create_release(queue_id: UInt32) -> HeliosKmdEscapeLeaseQueue
    HeliosKmdEscapeLeaseQueue.new(
      header: HeliosKmdEscapeHeader.create(ESC_RELEASE_SHM_QUEUE, WDDM_ABI_ESC_LEASE_QUEUE_SIZE.to_u32, 0_u32),
      queue_id: queue_id,
      queue_role: 0_u32,
      sync_slot_start: 0_u16,
      sync_slot_count: 0_u16,
      reserved0: 0_u32,
      session_epoch: 0_u64
    )
  end
end

# Fixed-width KMD Escape payload for `ESC_ALLOC_GET_GLOBAL_ID` (48 bytes, align 8).
#[repr(C)]
pub struct HeliosKmdEscapeAllocGlobalId
  header: HeliosKmdEscapeHeader  # 0x00..0x17 (24 B)
  kmt_alloc_handle: UInt32       # 0x18: D3DKMT_HANDLE allocation handle (in)
  reserved0: UInt32              # 0x1C: 0
  global_surf_id: UInt64         # 0x20: VM-scoped SharedResourceTable global_surf_id (out)
  allocation_size: UInt64        # 0x28: allocation byte size (out)
end

impl HeliosKmdEscapeAllocGlobalId
  pub def create(kmt_alloc_handle: UInt32) -> HeliosKmdEscapeAllocGlobalId
    HeliosKmdEscapeAllocGlobalId.new(
      header: HeliosKmdEscapeHeader.create(ESC_ALLOC_GET_GLOBAL_ID, WDDM_ABI_ESC_ALLOC_GLOBAL_ID_SIZE.to_u32, 0_u32),
      kmt_alloc_handle: kmt_alloc_handle,
      reserved0: 0_u32,
      global_surf_id: 0_u64,
      allocation_size: 0_u64
    )
  end
end

# Fixed-width KMD Escape payload for `ESC_ALLOC_SYNC_SLOT` / `ESC_FREE_SYNC_SLOT` (40 bytes, align 8).
#[repr(C)]
pub struct HeliosKmdEscapeSyncSlot
  header: HeliosKmdEscapeHeader  # 0x00..0x17 (24 B)
  sync_slot: UInt32              # 0x18: slot index [0..319] (out on alloc, in on free)
  partition: UInt32              # 0x1C: 0=UMD [0..319]
  initial_value: UInt64          # 0x20: initial value written/observed on alloc
end

impl HeliosKmdEscapeSyncSlot
  pub def create_alloc(initial_value: UInt64) -> HeliosKmdEscapeSyncSlot
    HeliosKmdEscapeSyncSlot.new(
      header: HeliosKmdEscapeHeader.create(ESC_ALLOC_SYNC_SLOT, WDDM_ABI_ESC_SYNC_SLOT_SIZE.to_u32, 0_u32),
      sync_slot: DMA_SYNC_SLOT_NONE,
      partition: 0_u32,
      initial_value: initial_value
    )
  end

  pub def create_free(sync_slot: UInt32) -> HeliosKmdEscapeSyncSlot
    HeliosKmdEscapeSyncSlot.new(
      header: HeliosKmdEscapeHeader.create(ESC_FREE_SYNC_SLOT, WDDM_ABI_ESC_SYNC_SLOT_SIZE.to_u32, 0_u32),
      sync_slot: sync_slot,
      partition: 0_u32,
      initial_value: 0_u64
    )
  end
end

# ============================================================================
# 3. Formally Verified Escape Bounds & Compile-Time `Mem.offset_of` Self-Check
# ============================================================================

# Validates a user-mode SHM sub-range request for `ESC_MAP_SHM_USER` (page-aligned, non-empty, in-bounds).
pub verified total def escape_map_range_valid?(
  offset_bytes: UInt64,
  length_bytes: UInt64,
  total_shm_size: UInt64
) -> res: Bool
  ensures res ==> (length_bytes > 0_u64 && (offset_bytes % 4096_u64) == 0_u64 && (length_bytes % 4096_u64) == 0_u64)
  ensures res ==> (offset_bytes <= total_shm_size && length_bytes <= total_shm_size - offset_bytes)

  return false if length_bytes == 0_u64
  return false if (offset_bytes % 4096_u64) != 0_u64 || (length_bytes % 4096_u64) != 0_u64
  offset_bytes <= total_shm_size && length_bytes <= total_shm_size - offset_bytes
end

# Verifies `HeliosDmaPrivateData` sync slot membership (either KMD [320..383] or NONE 0xFFFFFFFF).
pub verified total def dma_sync_slot_valid?(sync_slot: UInt32) -> res: Bool
  ensures (sync_slot == 0xFFFF_FFFF_u32) ==> res
  ensures (sync_slot >= 320_u32 && sync_slot < 384_u32) ==> res
  ensures (sync_slot < 320_u32) ==> !res

  sync_slot == DMA_SYNC_SLOT_NONE || (sync_slot >= 320_u32 && sync_slot < 384_u32)
end

# Compile-time folded `Mem.size_of` / `Mem.align_of` / `Mem.offset_of` parity gate for all 4 C-oracle structs.
pub def verify_wddm_abi_layouts -> Bool
  ok_umd =
    Mem.size_of[HeliosUmdPrivateDriverData]() == 64_u64 &&
    Mem.align_of[HeliosUmdPrivateDriverData]() == 8_u64 &&
    Mem.offset_of[HeliosUmdPrivateDriverData, :magic]() == 0_u64 &&
    Mem.offset_of[HeliosUmdPrivateDriverData, :version]() == 4_u64 &&
    Mem.offset_of[HeliosUmdPrivateDriverData, :global_surf_id]() == 8_u64 &&
    Mem.offset_of[HeliosUmdPrivateDriverData, :width]() == 16_u64 &&
    Mem.offset_of[HeliosUmdPrivateDriverData, :height]() == 20_u64 &&
    Mem.offset_of[HeliosUmdPrivateDriverData, :depth_or_layers]() == 24_u64 &&
    Mem.offset_of[HeliosUmdPrivateDriverData, :mip_levels]() == 28_u64 &&
    Mem.offset_of[HeliosUmdPrivateDriverData, :dxgi_format]() == 32_u64 &&
    Mem.offset_of[HeliosUmdPrivateDriverData, :vk_format]() == 36_u64 &&
    Mem.offset_of[HeliosUmdPrivateDriverData, :pitch]() == 40_u64 &&
    Mem.offset_of[HeliosUmdPrivateDriverData, :sample_count]() == 44_u64 &&
    Mem.offset_of[HeliosUmdPrivateDriverData, :flags]() == 48_u64 &&
    Mem.offset_of[HeliosUmdPrivateDriverData, :usage_flags]() == 52_u64 &&
    Mem.offset_of[HeliosUmdPrivateDriverData, :allocation_size]() == 56_u64

  ok_dma =
    Mem.size_of[HeliosDmaPrivateData]() == 48_u64 &&
    Mem.align_of[HeliosDmaPrivateData]() == 8_u64 &&
    Mem.offset_of[HeliosDmaPrivateData, :magic]() == 0_u64 &&
    Mem.offset_of[HeliosDmaPrivateData, :version]() == 4_u64 &&
    Mem.offset_of[HeliosDmaPrivateData, :opcode]() == 8_u64 &&
    Mem.offset_of[HeliosDmaPrivateData, :flags]() == 12_u64 &&
    Mem.offset_of[HeliosDmaPrivateData, :host_sem_id]() == 16_u64 &&
    Mem.offset_of[HeliosDmaPrivateData, :target_val]() == 24_u64 &&
    Mem.offset_of[HeliosDmaPrivateData, :global_surf_id]() == 32_u64 &&
    Mem.offset_of[HeliosDmaPrivateData, :sync_slot]() == 40_u64 &&
    Mem.offset_of[HeliosDmaPrivateData, :context_id]() == 44_u64

  ok_hdr =
    Mem.size_of[HeliosKmdEscapeHeader]() == 24_u64 &&
    Mem.align_of[HeliosKmdEscapeHeader]() == 4_u64 &&
    Mem.offset_of[HeliosKmdEscapeHeader, :magic]() == 0_u64 &&
    Mem.offset_of[HeliosKmdEscapeHeader, :version]() == 4_u64 &&
    Mem.offset_of[HeliosKmdEscapeHeader, :opcode]() == 8_u64 &&
    Mem.offset_of[HeliosKmdEscapeHeader, :payload_size]() == 12_u64 &&
    Mem.offset_of[HeliosKmdEscapeHeader, :status]() == 16_u64 &&
    Mem.offset_of[HeliosKmdEscapeHeader, :flags]() == 20_u64

  ok_map =
    Mem.size_of[HeliosKmdEscapeMapShm]() == 64_u64 &&
    Mem.align_of[HeliosKmdEscapeMapShm]() == 8_u64 &&
    Mem.offset_of[HeliosKmdEscapeMapShm, :header]() == 0_u64 &&
    Mem.offset_of[HeliosKmdEscapeMapShm, :offset_bytes]() == 24_u64 &&
    Mem.offset_of[HeliosKmdEscapeMapShm, :length_bytes]() == 32_u64 &&
    Mem.offset_of[HeliosKmdEscapeMapShm, :mapped_user_va]() == 40_u64 &&
    Mem.offset_of[HeliosKmdEscapeMapShm, :total_shm_size]() == 48_u64 &&
    Mem.offset_of[HeliosKmdEscapeMapShm, :map_flags]() == 56_u64 &&
    Mem.offset_of[HeliosKmdEscapeMapShm, :reserved]() == 60_u64

  ok_extra =
    Mem.size_of[HeliosKmdEscapeQueryShmInfo]() == 64_u64 &&
    Mem.size_of[HeliosKmdEscapeLeaseQueue]() == 48_u64 &&
    Mem.size_of[HeliosKmdEscapeAllocGlobalId]() == 48_u64 &&
    Mem.size_of[HeliosKmdEscapeSyncSlot]() == 40_u64

  ok_umd && ok_dma && ok_hdr && ok_map && ok_extra
end

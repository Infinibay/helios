# Helios KMD — Full WDDM 2.0/2.1 DxgkDdiQueryAdapterInfo Dispatcher (`KMD-04`)
# Owns:    DXGKQAITYPE_UMDRIVERPRIVATE, DRIVERCAPS (WDDM 2.0 0x2000), UMDRIVERNAME, UMOPENGLINFO,
#          QUERYSEGMENT / QUERYSEGMENT4 (Seg 1 VRAM >= 2 GiB w/ CpuHostAperture=0, Seg 2 Aperture 4 GiB),
#          GPUMMUCAPS (40-bit, 3-level, CPU_VIRTUAL), PAGETABLELEVELDESC (9+9+10, Seg 0),
#          SEGMENTMEMORYSTATE, HISTORYBUFFERPRECISION, MEMORYTRANSFERCAPS, NODEPERFDATA.
# Flow:    dxgkrnl.sys -> ddi_query_adapter_info -> writes directly to pOutputData (0 large stack locals!)
# Failure: returns STATUS_BUFFER_TOO_SMALL / STATUS_INVALID_PARAMETER / STATUS_NOT_SUPPORTED cleanly

module HeliosKmdDdiQuery
freestanding
no_alloc

import wddm_abi as abi
import gpuva as gpuva
import nt_ffi as nt
import adapter as adp

# ============================================================================
# 1. DXGKQAITYPE_DRIVERCAPS (1) — Full WDDM 2.0 Capabilities (RFC-0003 KMD-04)
#    Writes directly into pOutputData using verified helios_wddm.h offsets (0 large stack structs!).
# ============================================================================

def fill_driver_caps(out_addr: UInt64, out_size: UInt32) -> Int32
  return abi.STATUS_BUFFER_TOO_SMALL if out_addr == 0_u64 || out_size < 544_u32
  nt.zero_mem(out_addr, out_size.to_u64)

  # 0x000: HighestAcceptableAddress = -1 (all 64-bit physical addresses)
  Mem.volatile_write_u64(out_addr + 0_u64, 0xFFFFFFFFFFFFFFFF_u64)
  # 0x008: MaxAllocationListSlotId = 64
  Mem.volatile_write_u32(out_addr + 8_u64, 64_u32)
  # 0x010: ApertureSegmentCommitLimit = 4 GiB
  Mem.volatile_write_u64(out_addr + 16_u64, gpuva.DEFAULT_APERTURE_BYTES)
  # 0x018: MaxPointerWidth = 64, 0x01C: MaxPointerHeight = 64
  Mem.volatile_write_u32(out_addr + 24_u64, 64_u32)
  Mem.volatile_write_u32(out_addr + 28_u64, 64_u32)
  # 0x020: PointerCaps = Color (bit1) | MaskedColor (bit2) = 0x6
  Mem.volatile_write_u32(out_addr + 32_u64, 0x6_u32)
  # 0x024: InterruptMessageNumber = 0 (MSI-X Vec 0)
  Mem.volatile_write_u32(out_addr + 36_u64, 0_u32)
  # 0x028: NumberOfSwizzlingRanges = 0, 0x02C: MaxOverlays = 0
  # 0x030: GammaRampCaps = 0, 0x034: PresentationCaps = 0
  # 0x038: MaxQueuedFlipOnVSync = 2
  Mem.volatile_write_u32(out_addr + 56_u64, 2_u32)
  # 0x03C: FlipCaps: FlipOnVSyncWithHSync(0) | FlipOnVSyncMmIo(bit1=2) | FlipInterval(bit2=4) |
  #        FlipImmediateMmIo(bit3=8) | FlipIndependent(bit4=16) | FlipOnVSyncWithNoWait(bit5=32) = 0x3E
  Mem.volatile_write_u32(out_addr + 60_u64, 0x3E_u32)
  # 0x040: SchedulingCaps: MultiEngineAware(bit0=1) | VSyncPowerSaveAware(bit1=2) | CancelCommandAware(bit3=8) = 0x0B
  #        (Strictly omits NoHardwareScheduling which is invalid for WDDM 2.0!)
  Mem.volatile_write_u32(out_addr + 64_u64, 0x0B_u32)
  # 0x044: MemoryManagementCaps.Value: VirtualAddressingSupported(bit5=0x20) | GpuMmuSupported(bit6=0x40) = 0x60
  #        PagingNode at 0x048 = 0
  Mem.volatile_write_u32(out_addr + 68_u64, 0x60_u32)
  Mem.volatile_write_u32(out_addr + 72_u64, 0_u32)
  # 0x04C: GpuEngineTopology.NbAsymetricProcessingNodes = 2 (Engine 0 = 3D, Engine 1 = Copy)
  Mem.volatile_write_u32(out_addr + 76_u64, 2_u32)
  # 0x150 (336): WDDMVersion = DXGKDDI_WDDMv2_0 (0x2000)
  Mem.volatile_write_u32(out_addr + 336_u64, abi.DXGKDDI_WDDMV2_0)
  # 0x210 (528): PreemptionCaps: Graphics=DMA_BUFFER_BOUNDARY(100), Compute=DMA_BUFFER_BOUNDARY(100)
  Mem.volatile_write_u32(out_addr + 528_u64, abi.DXGK_PREEMPTION_DMA_BUFFER_BOUNDARY)
  Mem.volatile_write_u32(out_addr + 532_u64, abi.DXGK_PREEMPTION_DMA_BUFFER_BOUNDARY)
  # 0x218 (536): SupportNonVGA = TRUE (1)
  Mem.volatile_write_u8(out_addr + 536_u64, 1_u8)
  # 0x219 (537): SupportSmoothRotation = TRUE (1) — mandatory for WDDM >= 1.2 display adapters
  Mem.volatile_write_u8(out_addr + 537_u64, 1_u8)
  # 0x21A (538): SupportPerEngineTDR = TRUE (1)
  Mem.volatile_write_u8(out_addr + 538_u64, 1_u8)
  # 0x21B (539): SupportDirectFlip = TRUE (1)
  Mem.volatile_write_u8(out_addr + 539_u64, 1_u8)
  # 0x21C (540): SupportMultiPlaneOverlay = FALSE (0)
  Mem.volatile_write_u8(out_addr + 540_u64, 0_u8)
  # 0x21D (541): SupportRuntimePowerManagement = FALSE (0)
  # 0x21E (542): SupportSurpriseRemovalInHibernation = TRUE (1)
  Mem.volatile_write_u8(out_addr + 542_u64, 1_u8)
  abi.STATUS_SUCCESS
end

# ============================================================================
# 2. DXGKQAITYPE_QUERYSEGMENT4 (11) — Seg 1 Local VRAM (>= 2 GiB) + Seg 2 Aperture (4 GiB)
# ============================================================================

def fill_segment4(adp_addr: UInt64, out_addr: UInt64, out_size: UInt32) -> Int32
  min_sz = Mem.size_of[abi.DxgkQuerySegmentOut4]()
  return abi.STATUS_BUFFER_TOO_SMALL if out_addr == 0_u64 || out_size.to_u64 < min_sz

  desc_stride = Mem.size_of[abi.DXGK_SEGMENTDESCRIPTOR4]()
  desc_ptr = Mem.volatile_read_u64(out_addr + Mem.offset_of[abi.DxgkQuerySegmentOut4, :p_segment_descriptor]())
  # Win11 dxgmms2.sys passes SegmentDescriptorStride (0x68 = 104 B) IN before Pass 2!
  # Honor incoming stride when valid (>= sizeof(DXGK_SEGMENTDESCRIPTOR4), 8B-aligned, <= 4096 B).
  in_stride = Mem.volatile_read_u64(out_addr + Mem.offset_of[abi.DxgkQuerySegmentOut4, :segment_descriptor_stride]())
  eff_stride = gpuva.effective_segment_descriptor_stride(in_stride, desc_stride)

  # Pass 1 & Pass 2 metadata fields
  Mem.volatile_write_u32(out_addr + Mem.offset_of[abi.DxgkQuerySegmentOut4, :nb_segment](), 2_u32)
  Mem.volatile_write_u32(out_addr + Mem.offset_of[abi.DxgkQuerySegmentOut4, :paging_buffer_segment_id](), gpuva.SEG_ID_APERTURE)
  Mem.volatile_write_u32(out_addr + Mem.offset_of[abi.DxgkQuerySegmentOut4, :paging_buffer_size](), 65536_u32)
  Mem.volatile_write_u32(out_addr + Mem.offset_of[abi.DxgkQuerySegmentOut4, :paging_buffer_private_data_size](), 1024_u32)
  Mem.volatile_write_u64(out_addr + Mem.offset_of[abi.DxgkQuerySegmentOut4, :segment_descriptor_stride](), eff_stride)

  return abi.STATUS_SUCCESS if desc_ptr == 0_u64

  raw_vram = Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :host_vram_budget]())
  vram_sz = gpuva.effective_vram_budget(raw_vram)

  # Segment 1 (index 0): Local Host VRAM (>= 2 GiB, Aperture=0, DirectFlip=1, CpuHostAperture.SizeInPages=0!)
  s0 = desc_ptr
  nt.zero_mem(s0, eff_stride)
  s0_flags = abi.SEG_FLAG_DIRECT_FLIP | abi.SEG_FLAG_PRESERVED_STANDBY | abi.SEG_FLAG_LOCAL_BUDGET
  Mem.volatile_write_u32(s0 + Mem.offset_of[abi.DXGK_SEGMENTDESCRIPTOR4, :Flags](), s0_flags)
  Mem.volatile_write_u64(s0 + Mem.offset_of[abi.DXGK_SEGMENTDESCRIPTOR4, :BaseAddress](), 0x0000000100000000_u64)
  Mem.volatile_write_u64(s0 + Mem.offset_of[abi.DXGK_SEGMENTDESCRIPTOR4, :Size](), vram_sz)
  Mem.volatile_write_u64(s0 + Mem.offset_of[abi.DXGK_SEGMENTDESCRIPTOR4, :CommitLimit](), vram_sz)
  # CpuHostAperture.PhysicalAddress = 0, SizeInPages = 0 (strictly per RFC-0003!)

  # Segment 2 (index 1): System Aperture (4 GiB, Aperture=1, CpuVisible=1, CacheCoherent=1, PagingBufferSegmentId=2)
  s1 = desc_ptr + eff_stride
  nt.zero_mem(s1, eff_stride)
  s1_flags = abi.SEG_FLAG_APERTURE | abi.SEG_FLAG_CPU_VISIBLE | abi.SEG_FLAG_CACHE_COHERENT | abi.SEG_FLAG_NON_LOCAL_BUDGET
  Mem.volatile_write_u32(s1 + Mem.offset_of[abi.DXGK_SEGMENTDESCRIPTOR4, :Flags](), s1_flags)
  Mem.volatile_write_u64(s1 + Mem.offset_of[abi.DXGK_SEGMENTDESCRIPTOR4, :BaseAddress](), 0x0000001000000000_u64)
  Mem.volatile_write_u64(s1 + Mem.offset_of[abi.DXGK_SEGMENTDESCRIPTOR4, :Size](), gpuva.DEFAULT_APERTURE_BYTES)
  Mem.volatile_write_u64(s1 + Mem.offset_of[abi.DXGK_SEGMENTDESCRIPTOR4, :CommitLimit](), gpuva.DEFAULT_APERTURE_BYTES)

  abi.STATUS_SUCCESS
end

# ============================================================================
# 3. GPUMMUCAPS (13), PAGETABLELEVELDESC (14), UMDRIVERNAME & UMOPENGLINFO
# ============================================================================

def fill_gpu_mmu_caps(out_addr: UInt64, out_size: UInt32) -> Int32
  min_sz = Mem.size_of[abi.DXGK_GPUMMUCAPS]()
  return abi.STATUS_BUFFER_TOO_SMALL if out_addr == 0_u64 || out_size.to_u64 < min_sz
  nt.zero_mem(out_addr, out_size.to_u64)

  caps = abi.GPUMMU_READ_ONLY_SUPPORTED | abi.GPUMMU_NO_EXECUTE_SUPPORTED |
         abi.GPUMMU_ZERO_IN_PTE_SUPPORTED | abi.GPUMMU_CACHE_COHERENT_SUPPORTED |
         abi.GPUMMU_CACHED_PAGE_TABLES
  Mem.volatile_write_u32(out_addr + Mem.offset_of[abi.DXGK_GPUMMUCAPS, :Value](), caps)
  Mem.volatile_write_u32(out_addr + Mem.offset_of[abi.DXGK_GPUMMUCAPS, :PageTableUpdateMode](), abi.DXGK_PAGETABLEUPDATE_CPU_VIRTUAL)
  Mem.volatile_write_u32(out_addr + Mem.offset_of[abi.DXGK_GPUMMUCAPS, :VirtualAddressBitCount](), gpuva.GPUVA_BITS)
  Mem.volatile_write_u32(out_addr + Mem.offset_of[abi.DXGK_GPUMMUCAPS, :LeafPageTableSizeFor64KPagesInBytes](), 0_u32)
  Mem.volatile_write_u32(out_addr + Mem.offset_of[abi.DXGK_GPUMMUCAPS, :PageTableLevelCount](), gpuva.GPUVA_LEVEL_COUNT)
  Mem.volatile_write_u32(out_addr + Mem.offset_of[abi.DXGK_GPUMMUCAPS, :LegacyBehaviors](), 0_u32)
  abi.STATUS_SUCCESS
end

def fill_page_table_level_desc(in_addr: UInt64, in_size: UInt32, out_addr: UInt64, out_size: UInt32) -> Int32
  min_out = Mem.size_of[abi.DxgkPageTableLevelDesc]()
  return abi.STATUS_INVALID_PARAMETER if in_addr == 0_u64 || in_size < 2_u32
  return abi.STATUS_BUFFER_TOO_SMALL if out_addr == 0_u64 || out_size.to_u64 < min_out

  lvl = Mem.volatile_read_u16(in_addr).to_u32
  return abi.STATUS_INVALID_PARAMETER if lvl >= gpuva.GPUVA_LEVEL_COUNT

  nt.zero_mem(out_addr, out_size.to_u64)
  Mem.volatile_write_u32(out_addr + 0_u64, gpuva.page_table_level_bits(lvl))
  Mem.volatile_write_u32(out_addr + 4_u64, gpuva.GPUVA_PAGE_TABLE_SEG_ID) # Segment 0 (SysMem)
  Mem.volatile_write_u32(out_addr + 8_u64, gpuva.GPUVA_PAGE_TABLE_SEG_ID)
  Mem.volatile_write_u32(out_addr + 12_u64, gpuva.page_table_level_bytes(lvl))
  Mem.volatile_write_u32(out_addr + 16_u64, 4096_u32)
  abi.STATUS_SUCCESS
end

# D3DKMT_UMDFILENAMEINFO: Version (u32 +0), UmdFileName (WCHAR[260] +4) = 524 B
def fill_umd_driver_name(out_addr: UInt64, out_size: UInt32) -> Int32
  return abi.STATUS_BUFFER_TOO_SMALL if out_addr == 0_u64 || out_size < 524_u32
  ver = Mem.volatile_read_u32(out_addr)
  nt.zero_mem(out_addr + 4_u64, 520_u64)
  if ver == abi.KMTUMDVERSION_DX12
    nt.write_wide_ascii(out_addr + 4_u64, 260_u64, "helios_umd12.dll")
  else
    nt.write_wide_ascii(out_addr + 4_u64, 260_u64, "helios_umd11.dll")
  end
  abi.STATUS_SUCCESS
end

# D3DKMT_OPENGLINFO: UmdOpenGlIcdFileName (WCHAR[260] +0), Version (u32 +520), Flags (u32 +524) = 528 B
def fill_umd_opengl_info(out_addr: UInt64, out_size: UInt32) -> Int32
  return abi.STATUS_BUFFER_TOO_SMALL if out_addr == 0_u64 || out_size < 528_u32
  nt.zero_mem(out_addr, 528_u64)
  nt.write_wide_ascii(out_addr + 0_u64, 260_u64, "helios_ogl.dll")
  Mem.volatile_write_u32(out_addr + 520_u64, 1_u32)   # OpenGLVersion = 1
  Mem.volatile_write_u32(out_addr + 524_u64, 0x3_u32) # OpenGLFlags = 0x3
  abi.STATUS_SUCCESS
end

def fill_um_driver_private(adp_addr: UInt64, out_addr: UInt64, out_size: UInt32) -> Int32
  min_sz = Mem.size_of[abi.HeliosUmAdapterPrivate]()
  return abi.STATUS_BUFFER_TOO_SMALL if out_addr == 0_u64 || out_size.to_u64 < min_sz
  nt.zero_mem(out_addr, out_size.to_u64)

  Mem.volatile_write_u32(out_addr + Mem.offset_of[abi.HeliosUmAdapterPrivate, :magic](), abi.HELIOS_GPU_MAGIC)
  Mem.volatile_write_u32(out_addr + Mem.offset_of[abi.HeliosUmAdapterPrivate, :version](), 1_u32)
  Mem.volatile_write_u64(out_addr + Mem.offset_of[abi.HeliosUmAdapterPrivate, :total_shm_size](),
    Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :shm_total_size]()))
  Mem.volatile_write_u64(out_addr + Mem.offset_of[abi.HeliosUmAdapterPrivate, :kmd_private_bytes](),
    Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :kmd_priv_len]()))
  Mem.volatile_write_u64(out_addr + Mem.offset_of[abi.HeliosUmAdapterPrivate, :vram_budget_bytes](),
    Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :host_vram_budget]()))
  Mem.volatile_write_u32(out_addr + Mem.offset_of[abi.HeliosUmAdapterPrivate, :vendor_id](), abi.HELIOS_PCI_VENDOR_ID.to_u32)
  Mem.volatile_write_u32(out_addr + Mem.offset_of[abi.HeliosUmAdapterPrivate, :device_id](), abi.HELIOS_PCI_DEVICE_ID.to_u32)
  Mem.volatile_write_u32(out_addr + Mem.offset_of[abi.HeliosUmAdapterPrivate, :wddm_version](), abi.DXGKDDI_WDDMV2_0)
  Mem.volatile_write_u32(out_addr + Mem.offset_of[abi.HeliosUmAdapterPrivate, :queue_count](),
    Mem.volatile_read_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :shm_queue_count]()))
  Mem.volatile_write_u64(out_addr + Mem.offset_of[abi.HeliosUmAdapterPrivate, :features](), 0x3F_u64)
  Mem.volatile_write_u32(out_addr + Mem.offset_of[abi.HeliosUmAdapterPrivate, :preferred_width](),
    Mem.volatile_read_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :preferred_width]()))
  Mem.volatile_write_u32(out_addr + Mem.offset_of[abi.HeliosUmAdapterPrivate, :preferred_height](),
    Mem.volatile_read_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :preferred_height]()))
  abi.STATUS_SUCCESS
end

# DXGKQAITYPE_PHYSICALADAPTERCAPS (15):
#   NumExecutionNodes: u16 (+0), PagingNodeIndex: u16 (+2), pad (+4..+7),
#   DxgkPhysicalAdapterHandle: RawPtr (+8), Flags: u32 (+16, bit1=GpuMmuSupported), VPRPagingNode: u32 (+20)
def fill_physical_adapter_caps(adp_addr: UInt64, out_addr: UInt64, out_size: UInt32) -> Int32
  return abi.STATUS_BUFFER_TOO_SMALL if out_addr == 0_u64 || out_size < 20_u32
  existing_handle = Mem.volatile_read_u64(out_addr + 8_u64)
  nt.zero_mem(out_addr, out_size.to_u64)

  Mem.volatile_write_u16(out_addr + 0_u64, 2_u16) # NumExecutionNodes = 2 (3D + Copy)
  Mem.volatile_write_u16(out_addr + 2_u64, 0_u16) # PagingNodeIndex = 0
  dev_handle = if existing_handle != 0_u64
    existing_handle
  else
    Mem.volatile_read_u64(
      adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :dxgk]() + Mem.offset_of[abi.DxgkrnlInterface, :device_handle]()
    )
  end
  Mem.volatile_write_u64(out_addr + 8_u64, dev_handle)
  Mem.volatile_write_u32(out_addr + 16_u64, 0x02_u32) # Flags: GpuMmuSupported (bit 1)
  abi.STATUS_SUCCESS
end

# ============================================================================
# 4. Master DxgkDdiQueryAdapterInfo Entrypoint
# ============================================================================

#[extern_c(no_unwind, system)]
pub trusted def ddi_query_adapter_info(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  arg = nt.ptr_to_u64(arg_ptr)
  return abi.STATUS_INVALID_PARAMETER if adp_addr == 0_u64 || arg == 0_u64

  qtype = Mem.volatile_read_u32(arg + Mem.offset_of[abi.DxgkQueryAdapterInfoArg, :query_type]())
  in_addr = Mem.volatile_read_u64(arg + Mem.offset_of[abi.DxgkQueryAdapterInfoArg, :p_input_data]())
  in_sz = Mem.volatile_read_u32(arg + Mem.offset_of[abi.DxgkQueryAdapterInfoArg, :input_data_size]())
  out_addr = Mem.volatile_read_u64(arg + Mem.offset_of[abi.DxgkQueryAdapterInfoArg, :p_output_data]())
  out_sz = Mem.volatile_read_u32(arg + Mem.offset_of[abi.DxgkQueryAdapterInfoArg, :output_data_size]())

  if qtype == abi.DXGKQAITYPE_UMDRIVERPRIVATE
    fill_um_driver_private(adp_addr, out_addr, out_sz)
  elsif qtype == abi.DXGKQAITYPE_DRIVERCAPS
    fill_driver_caps(out_addr, out_sz)
  elsif qtype == abi.DXGKQAITYPE_UMDRIVERNAME && out_sz >= 524_u32
    fill_umd_driver_name(out_addr, out_sz)
  elsif qtype == abi.DXGKQAITYPE_UMOPENGLINFO && out_sz >= 528_u32
    fill_umd_opengl_info(out_addr, out_sz)
  elsif qtype == abi.DXGKQAITYPE_QUERYSEGMENT4
    fill_segment4(adp_addr, out_addr, out_sz)
  elsif qtype == abi.DXGKQAITYPE_GPUMMUCAPS
    fill_gpu_mmu_caps(out_addr, out_sz)
  elsif qtype == abi.DXGKQAITYPE_PAGETABLELEVELDESC
    fill_page_table_level_desc(in_addr, in_sz, out_addr, out_sz)
  elsif qtype == abi.DXGKQAITYPE_PHYSICALADAPTERCAPS
    fill_physical_adapter_caps(adp_addr, out_addr, out_sz)
  elsif qtype == abi.DXGKQAITYPE_NUMPOWERCOMPONENTS
    return abi.STATUS_BUFFER_TOO_SMALL if out_addr == 0_u64 || out_sz < 4_u32
    Mem.volatile_write_u32(out_addr, 0_u32)
    abi.STATUS_SUCCESS
  elsif qtype == abi.DXGKQAITYPE_PREFERREDGPUNODE
    return abi.STATUS_BUFFER_TOO_SMALL if out_addr == 0_u64 || out_sz < 4_u32
    Mem.volatile_write_u32(out_addr, 0_u32)
    abi.STATUS_SUCCESS
  elsif qtype == abi.DXGKQAITYPE_HISTORYBUFFERPRECISION
    return abi.STATUS_BUFFER_TOO_SMALL if out_addr == 0_u64 || out_sz < 4_u32
    Mem.volatile_write_u32(out_addr, 64_u32)
    abi.STATUS_SUCCESS
  elsif qtype == abi.DXGKQAITYPE_SEGMENTMEMORYSTATE || qtype == abi.DXGKQAITYPE_MEMORYTRANSFERCAPS || qtype == abi.DXGKQAITYPE_NODEPERFDATA
    return abi.STATUS_BUFFER_TOO_SMALL if out_addr == 0_u64 || out_sz == 0_u32
    nt.zero_mem(out_addr, out_sz.to_u64)
    abi.STATUS_SUCCESS
  else
    abi.STATUS_NOT_SUPPORTED
  end
end

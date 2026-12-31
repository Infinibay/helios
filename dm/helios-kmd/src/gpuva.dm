# Helios KMD — 3-Level 40-Bit GPUVA Address Space & Shadow Page Table (`no_alloc`)
# Owns:    3-level 40-bit GPUVA (10+9+9+12) verified decomposition, segment bounds (Seg 1 VRAM >= 2 GiB,
#          Seg 2 Aperture 4 GiB), PageTableLevelDesc geometry, and fixed-size shadow GPUVA -> sysmem_phys
#          lookup table for synchronous UPDATE_PAGE_TABLE & paging SIGNAL_MONITORED_FENCE.
# Flow:    ddi_query (GPUMMUCAPS/PAGETABLELEVELDESC), ddi_memory (BuildPagingBuffer/SetRootPageTable) -> gpuva
# Failure: out-of-range GPUVAs or unmapped entries return None/false; never allocates or panics

module HeliosKmdGpuVa
no_alloc

# ============================================================================
# 1. Frozen 3-Level 40-Bit GPUVA Geometry Constants (RFC-0003 KMD-04 & KMD-06)
# ============================================================================

pub const GPUVA_BITS: UInt32              = 40_u32
pub const GPUVA_PAGE_SHIFT: UInt64        = 12_u64
pub const GPUVA_PAGE_SIZE: UInt64         = 4096_u64
pub const GPUVA_PAGE_MASK: UInt64         = 4095_u64

# 3-level hierarchy: L0 = 9b (512 entries, 4 KiB), L1 = 9b (512 entries, 4 KiB), L2 = 10b (1024 entries, 8 KiB)
# Total: 12 + 9 + 9 + 10 = 40 bits (1 TiB virtual address space per process)
pub const GPUVA_LEVEL_COUNT: UInt32       = 3_u32
pub const GPUVA_L0_BITS: UInt32           = 9_u32
pub const GPUVA_L1_BITS: UInt32           = 9_u32
pub const GPUVA_L2_BITS: UInt32           = 10_u32
pub const GPUVA_PTE_SIZE: UInt32          = 8_u32
pub const GPUVA_L0_TABLE_BYTES: UInt32    = 4096_u32
pub const GPUVA_L1_TABLE_BYTES: UInt32    = 4096_u32
pub const GPUVA_L2_TABLE_BYTES: UInt32    = 8192_u32
pub const GPUVA_PAGE_TABLE_SEG_ID: UInt32 = 0_u32 # System Memory

# 1 TiB = 1 << 40
pub const GPUVA_MAX_ADDR: UInt64          = 1099511627775_u64 # (1 << 40) - 1
pub const GPUVA_ADDR_SPACE_BYTES: UInt64  = 1099511627776_u64 # 1 << 40

# Segment IDs (1-based in WDDM; 0 = System Memory)
pub const SEG_ID_SYSMEM: UInt32           = 0_u32
pub const SEG_ID_LOCAL_VRAM: UInt32       = 1_u32
pub const SEG_ID_APERTURE: UInt32         = 2_u32

pub const MIN_LOCAL_VRAM_BYTES: UInt64    = 2147483648_u64  # 2 GiB minimum per RFC-0003
pub const DEFAULT_APERTURE_BYTES: UInt64  = 4294967296_u64  # 4 GiB aperture

# PTE bit layout (64-bit)
pub const PTE_FLAG_VALID: UInt64          = 1_u64 << 0_u64
pub const PTE_FLAG_ZERO: UInt64           = 1_u64 << 1_u64
pub const PTE_FLAG_READ_ONLY: UInt64      = 1_u64 << 2_u64
pub const PTE_FLAG_NO_EXECUTE: UInt64     = 1_u64 << 3_u64
pub const PTE_FLAG_COHERENT: UInt64       = 1_u64 << 4_u64
pub const PTE_SEGMENT_SHIFT: UInt64       = 5_u64
pub const PTE_SEGMENT_MASK: UInt64        = 7_u64
pub const PTE_ADDR_MASK: UInt64           = 0x000FFFFFFFFFF000_u64

# Shadow page table capacity (power of 2 for O(1) linear-probing hash at DISPATCH_LEVEL, 0 allocs)
pub const SHADOW_PT_CAP: UInt64           = 512_u64
pub const SHADOW_PT_MASK: UInt64          = 511_u64

# ============================================================================
# 2. Formally Verified 3-Level 40-Bit GPUVA Decomposition & Round-Trip Proofs
# ============================================================================

pub verified total def gpuva_valid?(va: UInt64) -> res: Bool
  ensures res == (va <= 1099511627775_u64)

  va <= GPUVA_MAX_ADDR
end

pub verified total def gpuva_page_offset(va: UInt64) -> res: UInt64
  requires va <= 1099511627775_u64
  ensures  res < 4096_u64
  ensures  res == (va % 4096_u64)

  va % 4096_u64
end

pub verified total def gpuva_l0_index(va: UInt64) -> res: UInt64
  requires va <= 1099511627775_u64
  ensures  res < 512_u64
  ensures  res == ((va / 4096_u64) % 512_u64)

  (va / 4096_u64) % 512_u64
end

pub verified total def gpuva_l1_index(va: UInt64) -> res: UInt64
  requires va <= 1099511627775_u64
  ensures  res < 512_u64
  ensures  res == ((va / 2097152_u64) % 512_u64)

  (va / 2097152_u64) % 512_u64
end

pub verified total def gpuva_l2_index(va: UInt64) -> res: UInt64
  requires va <= 1099511627775_u64
  ensures  res < 1024_u64
  ensures  res == (va / 1073741824_u64)

  va / 1073741824_u64
end

# Reconstructs a 40-bit GPUVA from (l2, l1, l0, off) and proves exact round-trip identity!
pub verified total def gpuva_compose(l2: UInt64, l1: UInt64, l0: UInt64, off: UInt64) -> res: UInt64
  requires l2 < 1024_u64
  requires l1 < 512_u64
  requires l0 < 512_u64
  requires off < 4096_u64
  ensures  res <= 1099511627775_u64
  ensures  gpuva_l2_index(res) == l2
  ensures  gpuva_l1_index(res) == l1
  ensures  gpuva_l0_index(res) == l0
  ensures  gpuva_page_offset(res) == off

  l2 * 1073741824_u64 + l1 * 2097152_u64 + l0 * 4096_u64 + off
end

# Proves decomposing any valid 40-bit GPUVA and recomposing yields the exact original address.
pub verified total def gpuva_roundtrip_eq?(va: UInt64) -> res: Bool
  requires va <= 1099511627775_u64
  ensures  res == true

  l2 = gpuva_l2_index(va)
  l1 = gpuva_l1_index(va)
  l0 = gpuva_l0_index(va)
  off = gpuva_page_offset(va)
  gpuva_compose(l2, l1, l0, off) == va
end

# Proves page-table byte sizes match 2^(index_bits) * 8 bytes for all 3 levels.
pub verified total def page_table_level_bytes(level: UInt32) -> res: UInt32
  requires level < 3_u32
  ensures  (level == 0_u32 ==> res == 4096_u32)
  ensures  (level == 1_u32 ==> res == 4096_u32)
  ensures  (level == 2_u32 ==> res == 8192_u32)

  if level == 2_u32
    8192_u32
  else
    4096_u32
  end
end

pub verified total def page_table_level_bits(level: UInt32) -> res: UInt32
  requires level < 3_u32
  ensures  (level == 0_u32 ==> res == 9_u32)
  ensures  (level == 1_u32 ==> res == 9_u32)
  ensures  (level == 2_u32 ==> res == 10_u32)

  if level == 2_u32
    10_u32
  else
    9_u32
  end
end

# Proves segment allocation range stays strictly within reported segment bounds without overflow.
pub verified total def segment_range_valid?(seg_id: UInt32, offset: UInt64, len: UInt64, vram_bytes: UInt64) -> res: Bool
  requires vram_bytes >= 2147483648_u64
  requires vram_bytes <= 1099511627776_u64
  ensures  (len == 0_u64 ==> !res)
  ensures  (seg_id > 2_u32 ==> !res)
  ensures  (seg_id == 1_u32 && res ==> offset <= vram_bytes && len <= vram_bytes - offset)
  ensures  (seg_id == 2_u32 && res ==> offset <= 4294967296_u64 && len <= 4294967296_u64 - offset)

  return false if len == 0_u64
  if seg_id == 0_u32
    offset <= GPUVA_ADDR_SPACE_BYTES && len <= GPUVA_ADDR_SPACE_BYTES - offset
  elsif seg_id == 1_u32
    offset <= vram_bytes && len <= vram_bytes - offset
  elsif seg_id == 2_u32
    offset <= DEFAULT_APERTURE_BYTES && len <= DEFAULT_APERTURE_BYTES - offset
  else
    false
  end
end

# Clamps host-reported VRAM quota so WDDM always advertises >= 2 GiB (RFC-0003 KMD-04).
pub verified total def effective_vram_budget(host_vram_bytes: UInt64) -> res: UInt64
  ensures res >= 2147483648_u64
  ensures res <= 1099511627776_u64
  ensures (host_vram_bytes < 2147483648_u64 ==> res == 2147483648_u64)
  ensures (host_vram_bytes > 1099511627776_u64 ==> res == 1099511627776_u64)

  if host_vram_bytes < MIN_LOCAL_VRAM_BYTES
    MIN_LOCAL_VRAM_BYTES
  elsif host_vram_bytes > GPUVA_ADDR_SPACE_BYTES
    GPUVA_ADDR_SPACE_BYTES
  else
    host_vram_bytes
  end
end

# ============================================================================
# 3. Pre-Allocated `no_alloc` Shadow Page Table (`gpu_va_page -> sysmem_phys / cpu_va`)
#    Updated synchronously by UPDATE_PAGE_TABLE (~50 ns); queried by paging
#    SIGNAL_MONITORED_FENCE when MonitoredFenceCpuVa is NULL or paging-buffer encoded.
# ============================================================================

#[repr(C)]
pub struct ShadowPteEntry
  valid: UInt8
  segment_id: UInt8
  flags: UInt16
  proc_tag: UInt32
  gpu_va_page: UInt64
  phys_addr: UInt64
  cpu_va: UInt64
end

impl ShadowPteEntry
  pub def empty -> ShadowPteEntry
    ShadowPteEntry.new(
      valid: 0_u8,
      segment_id: 0_u8,
      flags: 0_u16,
      proc_tag: 0_u32,
      gpu_va_page: 0_u64,
      phys_addr: 0_u64,
      cpu_va: 0_u64
    )
  end
end

pub verified total def shadow_pt_hash(gpu_va_page: UInt64, proc_tag: UInt32) -> res: UInt64
  ensures res < 512_u64

  ((gpu_va_page / 4096_u64) ^ (proc_tag.to_u64 * 2654435761_u64)) & 511_u64
end

pub struct ShadowPageTable
  entries: FixedArray[ShadowPteEntry, 512]
  count: UInt32
  flush_gen: UInt64
end

impl ShadowPageTable
  pub def create -> ShadowPageTable
    ShadowPageTable.new(
      entries: FixedArray.filled(ShadowPteEntry.empty),
      count: 0_u32,
      flush_gen: 0_u64
    )
  end

  # Synchronous O(1)-amortized insert/update for UPDATE_PAGE_TABLE (zero heap allocations).
  pub def map_page!(
    proc_tag: UInt32,
    gpu_va: UInt64,
    phys_addr: UInt64,
    cpu_va: UInt64,
    segment_id: UInt8,
    flags: UInt16
  ) -> Bool
    return false if !gpuva_valid?(gpu_va)
    page_va = gpu_va - (gpu_va % 4096_u64)
    start = shadow_pt_hash(page_va, proc_tag)
    mut first_free: UInt64 = SHADOW_PT_CAP
    mut i: UInt64 = 0_u64
    while i < SHADOW_PT_CAP
      idx = (start + i) & SHADOW_PT_MASK
      e = @entries[idx.to_size]
      if e.valid != 0_u8 && e.proc_tag == proc_tag && e.gpu_va_page == page_va
        @entries[idx.to_size] = ShadowPteEntry.new(
          valid: 1_u8,
          segment_id: segment_id,
          flags: flags,
          proc_tag: proc_tag,
          gpu_va_page: page_va,
          phys_addr: phys_addr,
          cpu_va: cpu_va
        )
        return true
      end
      if e.valid == 0_u8 && first_free == SHADOW_PT_CAP
        first_free = idx
      end
      i += 1_u64
    end
    # If table full, evict home slot cleanly so paging fences always succeed.
    target = if first_free < SHADOW_PT_CAP then first_free else start end
    if @entries[target.to_size].valid == 0_u8
      @count += 1_u32
    end
    @entries[target.to_size] = ShadowPteEntry.new(
      valid: 1_u8,
      segment_id: segment_id,
      flags: flags,
      proc_tag: proc_tag,
      gpu_va_page: page_va,
      phys_addr: phys_addr,
      cpu_va: cpu_va
    )
    true
  end

  pub def unmap_page!(proc_tag: UInt32, gpu_va: UInt64) -> Bool
    return false if !gpuva_valid?(gpu_va)
    page_va = gpu_va - (gpu_va % 4096_u64)
    start = shadow_pt_hash(page_va, proc_tag)
    mut i: UInt64 = 0_u64
    while i < SHADOW_PT_CAP
      idx = (start + i) & SHADOW_PT_MASK
      e = @entries[idx.to_size]
      if e.valid != 0_u8 && e.proc_tag == proc_tag && e.gpu_va_page == page_va
        @entries[idx.to_size] = ShadowPteEntry.empty
        if @count > 0_u32
          @count -= 1_u32
        end
        return true
      end
      i += 1_u64
    end
    false
  end

  # Translates any GPUVA (including intra-page offset) -> physical address.
  pub def translate_phys(proc_tag: UInt32, gpu_va: UInt64) -> Option[UInt64]
    return None if !gpuva_valid?(gpu_va)
    off = gpu_va % 4096_u64
    page_va = gpu_va - off
    start = shadow_pt_hash(page_va, proc_tag)
    mut i: UInt64 = 0_u64
    while i < SHADOW_PT_CAP
      idx = (start + i) & SHADOW_PT_MASK
      e = @entries[idx.to_size]
      if e.valid != 0_u8 && e.proc_tag == proc_tag && e.gpu_va_page == page_va
        return Some(e.phys_addr + off)
      end
      i += 1_u64
    end
    None
  end

  # Translates any GPUVA -> mapped kernel CPU VA (when known) for direct atomic fence stores.
  pub def translate_cpu_va(proc_tag: UInt32, gpu_va: UInt64) -> Option[UInt64]
    return None if !gpuva_valid?(gpu_va)
    off = gpu_va % 4096_u64
    page_va = gpu_va - off
    start = shadow_pt_hash(page_va, proc_tag)
    mut i: UInt64 = 0_u64
    while i < SHADOW_PT_CAP
      idx = (start + i) & SHADOW_PT_MASK
      e = @entries[idx.to_size]
      if e.valid != 0_u8 && e.proc_tag == proc_tag && e.gpu_va_page == page_va && e.cpu_va != 0_u64
        return Some(e.cpu_va + off)
      end
      i += 1_u64
    end
    None
  end

  pub def invalidate_process!(proc_tag: UInt32) -> UInt32
    mut removed: UInt32 = 0_u32
    mut i: UInt64 = 0_u64
    while i < SHADOW_PT_CAP
      if @entries[i.to_size].valid != 0_u8 && @entries[i.to_size].proc_tag == proc_tag
        @entries[i.to_size] = ShadowPteEntry.empty
        removed += 1_u32
      end
      i += 1_u64
    end
    if @count >= removed
      @count -= removed
    else
      @count = 0_u32
    end
    @flush_gen += 1_u64
    removed
  end

  pub def flush_tlb!
    @flush_gen += 1_u64
  end
end

# Honors Win11 dxgmms2.sys incoming SegmentDescriptorStride (0x68 = 104 B) while staying
# compatible with Win10 (0x60 = 96 B) and Pass 1 zeroed queries.
pub verified total def effective_segment_descriptor_stride(in_stride: UInt64, min_stride: UInt64) -> res: UInt64
  requires min_stride >= 96_u64 && min_stride <= 4096_u64 && (min_stride % 8_u64) == 0_u64
  ensures  res >= min_stride && res <= 4096_u64 && (res % 8_u64) == 0_u64
  ensures  (in_stride >= min_stride && in_stride <= 4096_u64 && (in_stride % 8_u64) == 0_u64) ==> res == in_stride
  ensures  (in_stride < min_stride || in_stride > 4096_u64 || (in_stride % 8_u64) != 0_u64) ==> res == min_stride

  if in_stride >= min_stride && in_stride <= 4096_u64 && (in_stride % 8_u64) == 0_u64
    in_stride
  else
    min_stride
  end
end

# WDDM 2.0 DXGK_ALLOCATIONINFO segment selection rules (verified against Win11 dxgmms2.sys):
# - Staging / CpuVisible allocations: PreferredSegment = Seg 2 (Aperture, CpuVisible=1),
#   SupportedRead/WriteSegmentSet = 0x2 (exclusively Aperture so CpuVisible+Shareable passes
#   VIDMM_GLOBAL::VerifySupportedSegmentSetAndAdjustFlags).
# - GPU VRAM allocations (!CpuVisible): PreferredSegment = Seg 1 (Local VRAM),
#   SupportedRead/WriteSegmentSet = 0x3 (Seg 1 | Seg 2).
# - EvictionSegmentSet = 0 (evict to system memory; never specify an aperture segment!).
pub verified total def allocation_preferred_segment(is_staging: Bool) -> res: UInt32
  ensures (is_staging ==> res == 2_u32)
  ensures (!is_staging ==> res == 1_u32)

  if is_staging then SEG_ID_APERTURE else SEG_ID_LOCAL_VRAM end
end

pub verified total def allocation_supported_segment_set(is_staging: Bool) -> res: UInt32
  ensures (is_staging ==> res == 2_u32)
  ensures (!is_staging ==> res == 3_u32)

  if is_staging then 0x2_u32 else 0x3_u32 end
end

pub verified total def allocation_eviction_segment_set -> res: UInt32
  ensures res == 0_u32

  0_u32
end

# Win11 dxgkrnl.sys DXGDEVICE::CreateStandardAllocation (0x1403b7017..0x1403b70a6):
# SHADOWSURFACE (2), STAGINGSURFACE (3), and GDISURFACE (4) MUST be CpuVisible (Aperture Seg 2);
# SHAREDPRIMARYSURFACE (1) resides on Local VRAM Seg 1 (!CpuVisible).
pub verified total def standard_allocation_requires_cpu_visible?(std_type: UInt32) -> res: Bool
  ensures (std_type == 1_u32 ==> !res)
  ensures (std_type == 2_u32 ==> res)
  ensures (std_type == 3_u32 ==> res)
  ensures (std_type == 4_u32 ==> res)

  std_type == 2_u32 || std_type == 3_u32 || std_type == 4_u32
end

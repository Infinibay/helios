# Helios KMD — Categories C & D Callbacks: GPUVA, Shadow Page Tables, Paging, Process & Allocations
# Owns:    GetRootPageTableSize, SetRootPageTable, CreateProcess, DestroyProcess (unconditional
#          reclamation of leased queues, sync slots, shadow PT, and Helios contexts!),
#          FlushHeapTransitions, BuildPagingBuffer (ALL WDDM 2.0 opcodes + shadow PT UPDATE_PAGE_TABLE
#          & SIGNAL_MONITORED_FENCE), GetStandardAllocationDriverData, CreateAllocation, OpenAllocation,
#          CloseAllocation, DestroyAllocation, DestroyAllocation2, DescribeAllocation, UpdateAllocationProperty.
# Flow:    dxgkrnl.sys -> ddi_memory -> adapter / gpuva / alloc_state / shm_wire / nt_ffi
# Failure: zero heap allocations inside BuildPagingBuffer; strict bounds checks on all inputs

module HeliosKmdDdiMemory
freestanding
no_alloc

import wddm_abi as abi
import gpuva as gpuva
import shm_wire as wire
import alloc_state as astate
import nt_ffi as nt
import adapter as adp

# ============================================================================
# 1. Category C: Root Page Table & Process Lifecycle (KMD-06)
# ============================================================================

#[extern_c(no_unwind, system)]
pub trusted def ddi_get_root_page_table_size(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> UInt64
  _ = miniport_ctx
  arg = nt.ptr_to_u64(arg_ptr)
  if arg != 0_u64
    # DXGKARG_GETROOTPAGETABLESIZE: NumberOfPteRequested(+0, u32), PhysicalAdapterIndex(+4, u32)
    req_ptes = Mem.volatile_read_u32(arg + 0_u64)
    if req_ptes > 0_u32 && req_ptes <= 512_u32
      return 4096_u64
    end
  end
  # Default 3-level L2 root page table: 1024 PTEs * 8 B = 8192 B (RFC-0003 KMD-04)
  gpuva.GPUVA_L2_TABLE_BYTES.to_u64
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_set_root_page_table(miniport_ctx: RawPtr, arg_ptr: RawPtr)
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  arg = nt.ptr_to_u64(arg_ptr)
  return if adp_addr == 0_u64 || arg == 0_u64

  # DXGKARG_SETROOTPAGETABLE: hContext(+0), Address.SegmentId(+8), Address.SegmentOffset/Phys(+16), NumEntries(+24)
  h_ctx = Mem.volatile_read_u64(arg + 0_u64)
  seg_id = Mem.volatile_read_u32(arg + 8_u64)
  pt_addr = Mem.volatile_read_u64(arg + 16_u64)
  if h_ctx != 0_u64
    dev_addr = Mem.volatile_read_u64(h_ctx + Mem.offset_of[adp.HeliosKmdContext, :device_addr]())
    if dev_addr != 0_u64
      proc_addr = Mem.volatile_read_u64(dev_addr + Mem.offset_of[adp.HeliosKmdDevice, :h_kmd_process]())
      if proc_addr != 0_u64
        Mem.volatile_write_u32(proc_addr + Mem.offset_of[adp.HeliosKmdProcess, :root_pt_segment](), seg_id)
        Mem.volatile_write_u64(proc_addr + Mem.offset_of[adp.HeliosKmdProcess, :root_pt_phys](), pt_addr)
      end
    end
  end
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_create_process(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  arg = nt.ptr_to_u64(arg_ptr)
  return abi.STATUS_INVALID_PARAMETER if adp_addr == 0_u64 || arg == 0_u64

  # DXGKARG_CREATEPROCESS: hDxgkProcess(+0), hKmdProcess(+8, out), Flags(+16)
  h_dxgk_proc = Mem.volatile_read_u64(arg + 0_u64)
  proc_ptr = nt.kmd_alloc_zeroed(Mem.size_of[adp.HeliosKmdProcess](), abi.POOL_TAG_DEVICE)
  p_addr = nt.ptr_to_u64(proc_ptr)
  return abi.STATUS_INSUFFICIENT_RESOURCES if p_addr == 0_u64

  cur_pid = nt.current_process_id
  mut ptag = cur_pid
  if ptag == 0_u32
    tag_slot = adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :next_proc_tag]()
    ptag = Mem.volatile_read_u32(tag_slot)
    next_tag = if ptag >= 0x7FFFFFFE_u32 then 1_u32 else ptag + 1_u32 end
    Mem.volatile_write_u32(tag_slot, next_tag)
  end

  Mem.volatile_write_u64(p_addr + Mem.offset_of[adp.HeliosKmdProcess, :adapter_addr](), adp_addr)
  Mem.volatile_write_u64(p_addr + Mem.offset_of[adp.HeliosKmdProcess, :h_dxgk_process](), h_dxgk_proc)
  Mem.volatile_write_u32(p_addr + Mem.offset_of[adp.HeliosKmdProcess, :proc_tag](), ptag)
  # Mark lease summary active
  lease_off = p_addr + Mem.offset_of[adp.HeliosKmdProcess, :lease_summary]()
  Mem.volatile_write_u8(lease_off + Mem.offset_of[astate.ProcessLeaseSummary, :active](), 1_u8)
  Mem.volatile_write_u32(lease_off + Mem.offset_of[astate.ProcessLeaseSummary, :proc_id](), ptag)

  Mem.volatile_write_u64(arg + 8_u64, p_addr)
  abi.STATUS_SUCCESS
end

# Unconditionally reclaims ALL process-owned SHM queues, sync slots, shadow PT mappings,
# and notifies helios-host via OP_CTRL_DESTROY_CONTEXT for every context owned by this process!
#[extern_c(no_unwind, system)]
pub trusted def ddi_destroy_process(miniport_ctx: RawPtr, h_kmd_process: RawPtr) -> Int32
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  p_addr = nt.ptr_to_u64(h_kmd_process)
  return abi.STATUS_SUCCESS if adp_addr == 0_u64 || p_addr == 0_u64

  ptag = Mem.volatile_read_u32(p_addr + Mem.offset_of[adp.HeliosKmdProcess, :proc_tag]())

  # 1. Emit OP_CTRL_DESTROY_CONTEXT for every Helios context tracked on this process
  ctx_cnt = Mem.volatile_read_u32(p_addr + Mem.offset_of[adp.HeliosKmdProcess, :context_count]())
  lim_ctx = if ctx_cnt > 16_u32 then 16_u32 else ctx_cnt end
  ctx_arr = p_addr + Mem.offset_of[adp.HeliosKmdProcess, :context_ids]()
  mut c: UInt64 = 0_u64
  while c < lim_ctx.to_u64
    cid = Mem.volatile_read_u64(ctx_arr + c * 8_u64)
    if cid != 0_u64
      pay = wire.encode_destroy_context(cid)
      _ = adp.adapter_send_wddm_cmd(adp_addr, wire.OP_CTRL_DESTROY_CONTEXT, 0_u16, cid, pay, false)
    end
    c += 1_u64
  end

  # 2. Reclaim all leased SHM queues [1..63] owned by `ptag` (never touch Queue 0 = Q_KMD)
  # Notify helios-host on Q_KMD to reclaim every context & VRAM allocation owned by each dying queue
  # BEFORE returning the queue slot to the free pool!
  q_arr = adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :queue_owner_proc]()
  mut q: UInt64 = 1_u64
  while q < 64_u64
    if Mem.volatile_read_u32(q_arr + q * 4_u64) == ptag
      pay_q = wire.encode_reclaim_queue(q)
      _ = adp.adapter_send_wddm_cmd(adp_addr, wire.OP_CTRL_DESTROY_CONTEXT, 0_u16, wire.RECLAIM_QUEUE_CONTEXT_ID, pay_q, false)
      Mem.volatile_write_u32(q_arr + q * 4_u64, 0_u32)
    end
    q += 1_u64
  end

  # 3. Reclaim all leased UMD sync slots [0..319] owned by `ptag`
  s_arr = adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :sync_slot_owner_proc]()
  mut s: UInt64 = 0_u64
  while s < 320_u64
    if Mem.volatile_read_u32(s_arr + s * 4_u64) == ptag
      Mem.volatile_write_u32(s_arr + s * 4_u64, 0_u32)
    end
    s += 1_u64
  end

  # 4. Invalidate shadow page table entries for `ptag`
  spt_base = adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :shadow_pt]()
  e_stride = Mem.size_of[gpuva.ShadowPteEntry]()
  mut idx: UInt64 = 0_u64
  while idx < gpuva.SHADOW_PT_CAP
    e_addr = spt_base + idx * e_stride
    if Mem.volatile_read_u8(e_addr + 0_u64) != 0_u8 && Mem.volatile_read_u32(e_addr + 4_u64) == ptag
      Mem.volatile_write_u8(e_addr + 0_u64, 0_u8)
    end
    idx += 1_u64
  end

  nt.kmd_free_pool(h_kmd_process, abi.POOL_TAG_DEVICE)
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_flush_heap_transitions(miniport_ctx: RawPtr) -> Int32
  _ = miniport_ctx
  abi.STATUS_SUCCESS
end

# ============================================================================
# 2. Category C: DxgkDdiBuildPagingBuffer (ALL WDDM 2.0 Opcodes, Zero Alloc!)
# ============================================================================

# Inserts/updates a page in the adapter's pre-allocated ShadowPageTable at DISPATCH_LEVEL.
def shadow_pt_update_entry(adp_addr: UInt64, proc_tag: UInt32, gpu_va: UInt64, phys_addr: UInt64, cpu_va: UInt64, valid: UInt8)
  return if !gpuva.gpuva_valid?(gpu_va)
  page_va = gpu_va - (gpu_va % 4096_u64)
  start = gpuva.shadow_pt_hash(page_va, proc_tag)
  spt_base = adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :shadow_pt]()
  e_stride = Mem.size_of[gpuva.ShadowPteEntry]()

  mut first_free: UInt64 = gpuva.SHADOW_PT_CAP
  mut i: UInt64 = 0_u64
  while i < gpuva.SHADOW_PT_CAP
    idx = (start + i) & gpuva.SHADOW_PT_MASK
    e = spt_base + idx * e_stride
    ev = Mem.volatile_read_u8(e + 0_u64)
    ep = Mem.volatile_read_u32(e + 4_u64)
    eva = Mem.volatile_read_u64(e + 8_u64)
    if ev != 0_u8 && ep == proc_tag && eva == page_va
      Mem.volatile_write_u8(e + 0_u64, valid)
      Mem.volatile_write_u64(e + 16_u64, phys_addr)
      Mem.volatile_write_u64(e + 24_u64, cpu_va)
      return
    end
    if ev == 0_u8 && first_free == gpuva.SHADOW_PT_CAP
      first_free = idx
    end
    i += 1_u64
  end

  return if valid == 0_u8
  target = if first_free < gpuva.SHADOW_PT_CAP then first_free else start end
  e = spt_base + target * e_stride
  Mem.volatile_write_u8(e + 0_u64, 1_u8)
  Mem.volatile_write_u8(e + 1_u64, 0_u8)
  Mem.volatile_write_u16(e + 2_u64, 0_u16)
  Mem.volatile_write_u32(e + 4_u64, proc_tag)
  Mem.volatile_write_u64(e + 8_u64, page_va)
  Mem.volatile_write_u64(e + 16_u64, phys_addr)
  Mem.volatile_write_u64(e + 24_u64, cpu_va)
end

# Looks up a GPUVA in the adapter's pre-allocated ShadowPageTable -> mapped CPU VA (0 if unknown).
pub def shadow_pt_lookup_cpu_va(adp_addr: UInt64, proc_tag: UInt32, gpu_va: UInt64) -> UInt64
  return 0_u64 if adp_addr == 0_u64 || !gpuva.gpuva_valid?(gpu_va)
  off = gpu_va % 4096_u64
  page_va = gpu_va - off
  start = gpuva.shadow_pt_hash(page_va, proc_tag)
  spt_base = adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :shadow_pt]()
  e_stride = Mem.size_of[gpuva.ShadowPteEntry]()

  mut i: UInt64 = 0_u64
  while i < gpuva.SHADOW_PT_CAP
    idx = (start + i) & gpuva.SHADOW_PT_MASK
    e = spt_base + idx * e_stride
    ev = Mem.volatile_read_u8(e + 0_u64)
    ep = Mem.volatile_read_u32(e + 4_u64)
    eva = Mem.volatile_read_u64(e + 8_u64)
    if ev != 0_u8 && ep == proc_tag && eva == page_va
      cva = Mem.volatile_read_u64(e + 24_u64)
      res = if cva != 0_u64 then cva + off else 0_u64 end
      return res
    end
    i += 1_u64
  end
  0_u64
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_build_paging_buffer(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  arg = nt.ptr_to_u64(arg_ptr)
  return abi.STATUS_INVALID_PARAMETER if adp_addr == 0_u64 || arg == 0_u64

  # DXGKARG_BUILDPAGINGBUFFER (x64):
  #   pDmaBuffer(+0), DmaSize(+8), pDmaBufferPrivateData(+16), DmaBufferPrivateDataSize(+24),
  #   Operation(+28 = 0x1C, u32), MultipassOffset(+32 = 0x20, u32), pad(+36, 4B), OperationUnion(+40 = 0x28...)
  op = Mem.volatile_read_u32(arg + 28_u64)
  u_base = arg + 40_u64

  if op == abi.DXGK_OPERATION_UPDATE_PAGE_TABLE
    # DXGK_BUILDPAGINGBUFFER_UPDATEPAGETABLE (CPU_VIRTUAL mode, exact Win11 x64 offsets):
    #   PageTableLevel(+0), hAllocation(+8), PageTableAddress(+16, 16B union: CpuVirtual at +16),
    #   pPageTableEntries(+32), StartIndex(+40), NumPageTableEntries(+44),
    #   Reserved0(+48), Flags(+52), DriverProtection(+56), AllocationOffsetInBytes(+64),
    #   hProcess(+72), UpdateMode(+80), pPageTableEntries64KB(+88), FirstPteVirtualAddress(+96)
    pt_level = Mem.volatile_read_u32(u_base + 0_u64)
    pt_cpu_va = Mem.volatile_read_u64(u_base + 16_u64)
    p_entries = Mem.volatile_read_u64(u_base + 32_u64)
    start_idx = Mem.volatile_read_u32(u_base + 40_u64).to_u64
    num_ptes = Mem.volatile_read_u32(u_base + 44_u64).to_u64
    u_flags = Mem.volatile_read_u32(u_base + 52_u64)
    h_proc = Mem.volatile_read_u64(u_base + 72_u64)
    first_va = Mem.volatile_read_u64(u_base + 96_u64)
    ptag = if h_proc != 0_u64 then Mem.volatile_read_u32(h_proc + Mem.offset_of[adp.HeliosKmdProcess, :proc_tag]()) else 0_u32 end

    max_entries = if pt_level == 2_u32 then 1024_u64 else 512_u64 end
    if pt_cpu_va != 0_u64 && start_idx < max_entries
      eff_cnt = if num_ptes <= max_entries - start_idx then num_ptes else max_entries - start_idx end
      repeat_single = (u_flags & 1_u32) != 0_u32
      mut k: UInt64 = 0_u64
      while k < eff_cnt
        mut pte_val: UInt64 = 0_u64
        if p_entries != 0_u64
          src_off = if repeat_single then 0_u64 else k * 8_u64 end
          pte_val = Mem.volatile_read_u64(p_entries + src_off)
        end
        # Write 8-byte PTE directly into CPU-virtual System Memory page table (CPU_VIRTUAL mode)
        Mem.volatile_write_u64(pt_cpu_va + (start_idx + k) * 8_u64, pte_val)

        # Synchronously mirror Leaf (L0) PTEs into shadow GPUVA->phys table (~50 ns, 0 allocs!)
        if pt_level == 0_u32 && first_va <= gpuva.GPUVA_MAX_ADDR
          va_k = first_va + k * 4096_u64
          valid_bit = if (pte_val & gpuva.PTE_FLAG_VALID) != 0_u64 then 1_u8 else 0_u8 end
          phys_k = pte_val & gpuva.PTE_ADDR_MASK
          shadow_pt_update_entry(adp_addr, ptag, va_k, phys_k, 0_u64, valid_bit)
        end
        k += 1_u64
      end
    end
    abi.STATUS_SUCCESS
  elsif op == abi.DXGK_OPERATION_FLUSH_TLB
    # Bump shadow page table flush generation counter
    gen_addr = adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :shadow_pt]() + Mem.offset_of[gpuva.ShadowPageTable, :flush_gen]()
    g = Mem.volatile_read_u64(gen_addr)
    Mem.volatile_write_u64(gen_addr, g + 1_u64)
    abi.STATUS_SUCCESS
  elsif op == abi.DXGK_OPERATION_SIGNAL_MONITORED_FENCE
    # DXGK_BUILDPAGINGBUFFER_SIGNALMONITOREDFENCE:
    #   MonitoredFenceGpuVa(+0), MonitoredFenceValue(+8)
    # Write directly to the monitored fence's mapped CPU VA if known.
    # NEVER advance HostStatusBlock CL3 kmd_fence_completed (Node 0 SubmissionFenceId
    # namespace), which would clobber in-flight 3D submissions and trigger BugCheck 0x119.
    fence_gpu_va = Mem.volatile_read_u64(u_base + 0_u64)
    fence_val = Mem.volatile_read_u64(u_base + 8_u64)
    cva = shadow_pt_lookup_cpu_va(adp_addr, 0_u32, fence_gpu_va)
    if cva != 0_u64
      Atomic.store_u64_release(cva, fence_val)
    end
    abi.STATUS_SUCCESS
  elsif op == abi.DXGK_OPERATION_TRANSFER ||
        op == abi.DXGK_OPERATION_FILL ||
        op == abi.DXGK_OPERATION_DISCARD_CONTENT ||
        op == abi.DXGK_OPERATION_READ_PHYSICAL ||
        op == abi.DXGK_OPERATION_WRITE_PHYSICAL ||
        op == abi.DXGK_OPERATION_MAP_APERTURE_SEGMENT ||
        op == abi.DXGK_OPERATION_UNMAP_APERTURE_SEGMENT ||
        op == abi.DXGK_OPERATION_SPECIAL_LOCK_TRANSFER ||
        op == abi.DXGK_OPERATION_VIRTUAL_TRANSFER ||
        op == abi.DXGK_OPERATION_VIRTUAL_FILL ||
        op == abi.DXGK_OPERATION_INIT_CONTEXT_RESOURCE ||
        op == abi.DXGK_OPERATION_UPDATE_CONTEXT_ALLOCATION ||
        op == abi.DXGK_OPERATION_COPY_PAGE_TABLE_ENTRIES ||
        op == abi.DXGK_OPERATION_NOTIFY_RESIDENCY
    # Virtualized coherent host-backed segments complete paging metadata cleanly in-place
    abi.STATUS_SUCCESS
  else
    abi.STATUS_SUCCESS
  end
end

# ============================================================================
# 3. Category D: Standard Surfaces & Allocation Lifecycle (KMD-07)
# ============================================================================

#[extern_c(no_unwind, system)]
pub trusted def ddi_get_standard_allocation_driver_data(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  _ = miniport_ctx
  arg = nt.ptr_to_u64(arg_ptr)
  return abi.STATUS_INVALID_PARAMETER if arg == 0_u64

  # DXGKARG_GETSTANDARDALLOCATIONDRIVERDATA:
  #   StandardAllocationType(+0), pStandardDesc(+8), pAllocationPrivateDriverData(+16),
  #   AllocationPrivateDriverDataSize(+24), pResourcePrivateDriverData(+32), ResourcePrivateDriverDataSize(+40)
  std_type = Mem.volatile_read_u32(arg + 0_u64)
  desc_addr = Mem.volatile_read_u64(arg + 8_u64)
  alloc_priv = Mem.volatile_read_u64(arg + 16_u64)
  priv_sz = Mem.size_of[abi.HeliosUmdPrivateDriverData]().to_u32 # 64 B

  Mem.volatile_write_u32(arg + 24_u64, priv_sz)
  Mem.volatile_write_u32(arg + 40_u64, 0_u32)

  mut w: UInt32 = 1920_u32
  mut h: UInt32 = 1080_u32
  mut fmt: UInt32 = abi.D3DDDIFMT_A8R8G8B8
  mut flags: UInt32 = 0_u32

  if desc_addr != 0_u64
    if std_type == abi.D3DKMDT_STANDARDALLOCATION_SHAREDPRIMARYSURFACE
      w = Mem.volatile_read_u32(desc_addr + 0_u64)
      h = Mem.volatile_read_u32(desc_addr + 4_u64)
      fmt = Mem.volatile_read_u32(desc_addr + 8_u64)
      flags = abi.HELIOS_ALLOC_FLAG_PRIMARY | abi.HELIOS_ALLOC_FLAG_SHARED
    elsif std_type == abi.D3DKMDT_STANDARDALLOCATION_SHADOWSURFACE ||
          std_type == abi.D3DKMDT_STANDARDALLOCATION_STAGINGSURFACE ||
          std_type == abi.D3DKMDT_STANDARDALLOCATION_GDISURFACE
      w = Mem.volatile_read_u32(desc_addr + 0_u64)
      h = Mem.volatile_read_u32(desc_addr + 4_u64)
      # Note: D3DKMDT_STAGINGSURFACEDATA has [OUT] Pitch at +8 (no Format field); keep D3DDDIFMT_A8R8G8B8.
      if std_type != abi.D3DKMDT_STANDARDALLOCATION_STAGINGSURFACE
        fmt = Mem.volatile_read_u32(desc_addr + 8_u64)
      end
      # Win11 dxgkrnl.sys DXGDEVICE::CreateStandardAllocation requires CpuVisible=1 (Aperture Seg 2)
      # for ALL THREE: SHADOWSURFACE (2), STAGINGSURFACE (3), and GDISURFACE (4).
      flags = if gpuva.standard_allocation_requires_cpu_visible?(std_type) then abi.HELIOS_ALLOC_FLAG_STAGING else 0_u32 end
    end
  end
  if w == 0_u32 then w = 64_u32 end
  if h == 0_u32 then h = 64_u32 end
  pitch = w * 4_u32

  # Write [OUT] Pitch back into pStandardDesc on BOTH passes (Pass 1 size query & Pass 2 data fill):
  #   SHADOWSURFACE (2): +12, STAGINGSURFACE (3): +8, GDISURFACE (4): +20
  if desc_addr != 0_u64
    if std_type == abi.D3DKMDT_STANDARDALLOCATION_SHADOWSURFACE
      Mem.volatile_write_u32(desc_addr + 12_u64, pitch)
    elsif std_type == abi.D3DKMDT_STANDARDALLOCATION_STAGINGSURFACE
      Mem.volatile_write_u32(desc_addr + 8_u64, pitch)
    elsif std_type == abi.D3DKMDT_STANDARDALLOCATION_GDISURFACE
      Mem.volatile_write_u32(desc_addr + 20_u64, pitch)
    end
  end

  return abi.STATUS_SUCCESS if alloc_priv == 0_u64
  nt.zero_mem(alloc_priv, priv_sz.to_u64)
  alloc_sz = ((pitch.to_u64 * h.to_u64 + 4095_u64) / 4096_u64) * 4096_u64

  Mem.volatile_write_u32(alloc_priv + Mem.offset_of[abi.HeliosUmdPrivateDriverData, :magic](), abi.HELIOS_UMD_PRIVATE_DATA_MAGIC)
  Mem.volatile_write_u32(alloc_priv + Mem.offset_of[abi.HeliosUmdPrivateDriverData, :version](), abi.HELIOS_UMD_PRIVATE_DATA_VERSION)
  Mem.volatile_write_u64(alloc_priv + Mem.offset_of[abi.HeliosUmdPrivateDriverData, :global_surf_id](), 0_u64)
  Mem.volatile_write_u32(alloc_priv + Mem.offset_of[abi.HeliosUmdPrivateDriverData, :width](), w)
  Mem.volatile_write_u32(alloc_priv + Mem.offset_of[abi.HeliosUmdPrivateDriverData, :height](), h)
  Mem.volatile_write_u32(alloc_priv + Mem.offset_of[abi.HeliosUmdPrivateDriverData, :depth_or_layers](), 1_u32)
  Mem.volatile_write_u32(alloc_priv + Mem.offset_of[abi.HeliosUmdPrivateDriverData, :mip_levels](), 1_u32)
  Mem.volatile_write_u32(alloc_priv + Mem.offset_of[abi.HeliosUmdPrivateDriverData, :dxgi_format](), fmt)
  Mem.volatile_write_u32(alloc_priv + Mem.offset_of[abi.HeliosUmdPrivateDriverData, :vk_format](), 44_u32) # B8G8R8A8_UNORM
  Mem.volatile_write_u32(alloc_priv + Mem.offset_of[abi.HeliosUmdPrivateDriverData, :pitch](), pitch)
  Mem.volatile_write_u32(alloc_priv + Mem.offset_of[abi.HeliosUmdPrivateDriverData, :sample_count](), 1_u32)
  Mem.volatile_write_u32(alloc_priv + Mem.offset_of[abi.HeliosUmdPrivateDriverData, :flags](), flags)
  Mem.volatile_write_u64(alloc_priv + Mem.offset_of[abi.HeliosUmdPrivateDriverData, :allocation_size](), alloc_sz)
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_create_allocation(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  arg = nt.ptr_to_u64(arg_ptr)
  return abi.STATUS_INVALID_PARAMETER if adp_addr == 0_u64 || arg == 0_u64

  # DXGKARG_CREATEALLOCATION:
  #   pPrivateDriverData(+0), PrivateDriverDataSize(+8), NumAllocations(+12), pAllocationInfo(+16), hResource(+24), Flags(+32)
  num_allocs = Mem.volatile_read_u32(arg + 12_u64)
  alloc_arr = Mem.volatile_read_u64(arg + 16_u64)
  return abi.STATUS_INVALID_PARAMETER if num_allocs == 0_u32 || alloc_arr == 0_u64

  # DXGK_ALLOCATIONINFO (x64 Win11 dxgkrnl.sys verified 0x58 = 88 B stride):
  #   pPrivateDriverData(+0), PrivateDriverDataSize(+8), Alignment(+12), Size(+16), PitchAlignedSize(+24),
  #   HintedBank(+32), PreferredSegment(+36), SupportedReadSegmentSet(+40), SupportedWriteSegmentSet(+44),
  #   EvictionSegmentSet(+48), MaximumRenamingListLength(+52), hAllocation(+56), Flags(+64),
  #   pAllocationUsageHint(+72), AllocationPriority(+80), Flags2(+84) -> total 88 B
  mut i: UInt64 = 0_u64
  while i < num_allocs.to_u64
    info = alloc_arr + i * 88_u64
    p_priv = Mem.volatile_read_u64(info + 0_u64)
    priv_sz = Mem.volatile_read_u32(info + 8_u64)

    alloc_ptr = nt.kmd_alloc_zeroed(Mem.size_of[adp.HeliosKmdAllocation](), abi.POOL_TAG_ALLOC)
    a_addr = nt.ptr_to_u64(alloc_ptr)
    return abi.STATUS_INSUFFICIENT_RESOURCES if a_addr == 0_u64

    Mem.volatile_write_u64(a_addr + Mem.offset_of[adp.HeliosKmdAllocation, :adapter_addr](), adp_addr)
    umd_dst = a_addr + Mem.offset_of[adp.HeliosKmdAllocation, :umd_data]()
    mut global_id: UInt64 = 0_u64
    mut width: UInt32 = 64_u32
    mut height: UInt32 = 64_u32
    mut vk_fmt: Int32 = 44_i32
    mut alloc_flags: UInt32 = 0_u32
    mut alloc_bytes: UInt64 = 4096_u64

    if p_priv != 0_u64 && priv_sz.to_u64 >= Mem.size_of[abi.HeliosUmdPrivateDriverData]() &&
       Mem.volatile_read_u32(p_priv) == abi.HELIOS_UMD_PRIVATE_DATA_MAGIC
      nt.copy_mem(umd_dst, p_priv, Mem.size_of[abi.HeliosUmdPrivateDriverData]())
      global_id = Mem.volatile_read_u64(umd_dst + Mem.offset_of[abi.HeliosUmdPrivateDriverData, :global_surf_id]())
      width = Mem.volatile_read_u32(umd_dst + Mem.offset_of[abi.HeliosUmdPrivateDriverData, :width]())
      height = Mem.volatile_read_u32(umd_dst + Mem.offset_of[abi.HeliosUmdPrivateDriverData, :height]())
      vk_fmt = Mem.volatile_read_u32(umd_dst + Mem.offset_of[abi.HeliosUmdPrivateDriverData, :vk_format]()).to_i32
      alloc_flags = Mem.volatile_read_u32(umd_dst + Mem.offset_of[abi.HeliosUmdPrivateDriverData, :flags]())
      alloc_bytes = Mem.volatile_read_u64(umd_dst + Mem.offset_of[abi.HeliosUmdPrivateDriverData, :allocation_size]())
    end

    if alloc_bytes < 4096_u64 then alloc_bytes = 4096_u64 end
    alloc_bytes = ((alloc_bytes + 4095_u64) / 4096_u64) * 4096_u64

    # Host backing: if global_surf_id == 0 -> synchronous OP_WDDM_CREATE_STANDARD_SURFACE (0x0B00)
    # so KMD receives the authoritative host SharedResourceTable gid (zero ID desync with UMD 0x0160!);
    # else -> OP_WDDM_PIN_SHARED_SURFACE (0x0B01) (RFC-0003 KMD-07)!
    if global_id == 0_u64
      ew = if width > 0_u32 then width else 64_u32 end
      eh = if height > 0_u32 then height else 64_u32 end
      pay = wire.encode_create_standard_surface(ew, eh, if vk_fmt != 0_i32 then vk_fmt else 44_i32 end, 0_u32)
      host_gid = adp.adapter_call_wddm_rpc_u64(adp_addr, wire.OP_WDDM_CREATE_STANDARD_SURFACE, 0_u64, pay)
      if host_gid != 0_u64
        global_id = host_gid
      else
        sid_slot = adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :next_std_surf_id]()
        global_id = Mem.volatile_read_u64(sid_slot)
        Mem.volatile_write_u64(sid_slot, global_id + 1_u64)
      end
      Mem.volatile_write_u64(umd_dst + Mem.offset_of[abi.HeliosUmdPrivateDriverData, :global_surf_id](), global_id)
      # Write authoritative host gid back to [IN/OUT] pAllocationPrivateDriverData so dxgkrnl hands
      # the live global_surf_id to DWM / UMD11 ddi_open_resource (prevents vk_img_h == 0 black primary!).
      if p_priv != 0_u64 && priv_sz.to_u64 >= Mem.size_of[abi.HeliosUmdPrivateDriverData]() &&
         Mem.volatile_read_u32(p_priv) == abi.HELIOS_UMD_PRIVATE_DATA_MAGIC
        Mem.volatile_write_u64(p_priv + Mem.offset_of[abi.HeliosUmdPrivateDriverData, :global_surf_id](), global_id)
      end
      Mem.volatile_write_u8(a_addr + Mem.offset_of[adp.HeliosKmdAllocation, :is_standard_surface](), 1_u8)
    else
      pay = wire.encode_surface_id(global_id)
      _ = adp.adapter_send_wddm_cmd(adp_addr, wire.OP_WDDM_PIN_SHARED_SURFACE, 0_u16, 0_u64, pay, false)
    end

    Mem.volatile_write_u64(a_addr + Mem.offset_of[adp.HeliosKmdAllocation, :global_surf_id](), global_id)
    ref_off = a_addr + Mem.offset_of[adp.HeliosKmdAllocation, :ref_state]()
    Mem.volatile_write_u64(ref_off + Mem.offset_of[astate.AllocRefState, :global_surf_id](), global_id)
    Mem.volatile_write_u32(ref_off + Mem.offset_of[astate.AllocRefState, :kmd_refs](), 1_u32)

    is_staging = (alloc_flags & abi.HELIOS_ALLOC_FLAG_STAGING) != 0_u32
    pref_seg = gpuva.allocation_preferred_segment(is_staging)
    supp_segs = gpuva.allocation_supported_segment_set(is_staging)
    evict_segs = gpuva.allocation_eviction_segment_set()
    Mem.volatile_write_u32(a_addr + Mem.offset_of[adp.HeliosKmdAllocation, :preferred_segment](), pref_seg)

    # Populate DXGK_ALLOCATIONINFO outputs for VidMm (WDK + Win11 dxgmms2.sys verified):
    # - EvictionSegmentSet MUST be 0 (evict to sysmem; never specify an aperture segment!)
    # - CpuVisible (is_staging) allocations MUST specify aperture-only (0x2) in SupportedRead/WriteSegmentSet
    # - PitchAlignedSize = 0 (neither segment has PitchAlignment)
    # - AllocationPriority = D3DDDI_ALLOCATIONPRIORITY_NORMAL (0x78000000, non-zero per dxgkrnl.sys)
    Mem.volatile_write_u32(info + 12_u64, 4096_u32)          # Alignment = 4 KiB
    Mem.volatile_write_u64(info + 16_u64, alloc_bytes)       # Size
    Mem.volatile_write_u64(info + 24_u64, 0_u64)             # PitchAlignedSize = 0 (no PitchAlignment segment)
    Mem.volatile_write_u32(info + 36_u64, pref_seg)          # PreferredSegment (Seg 1 or Seg 2)
    Mem.volatile_write_u32(info + 40_u64, supp_segs)         # SupportedReadSegmentSet (0x2 if staging, else 0x3)
    Mem.volatile_write_u32(info + 44_u64, supp_segs)         # SupportedWriteSegmentSet (0x2 if staging, else 0x3)
    Mem.volatile_write_u32(info + 48_u64, evict_segs)        # EvictionSegmentSet = 0 (evict to sysmem)
    Mem.volatile_write_u64(info + 56_u64, a_addr)            # hAllocation
    # Flags: CpuVisible (bit 0) only on Aperture/staging segment (never set bit 14 HistoryBuffer on primaries!)
    out_flags: UInt32 = if is_staging then 1_u32 else 0_u32 end
    Mem.volatile_write_u32(info + 64_u64, out_flags)
    Mem.volatile_write_u32(info + 80_u64, 0x78000000_u32)    # AllocationPriority = D3DDDI_ALLOCATIONPRIORITY_NORMAL
    i += 1_u64
  end
  abi.STATUS_SUCCESS
end

# WDK signature: DxgkDdiOpenAllocation(IN_CONST_HANDLE hDevice, IN_CONST_PDXGKARG_OPENALLOCATION pOpenAllocation)
#[extern_c(no_unwind, system)]
pub trusted def ddi_open_allocation(h_device: RawPtr, arg_ptr: RawPtr) -> Int32
  dev_addr = nt.ptr_to_u64(h_device)
  arg = nt.ptr_to_u64(arg_ptr)
  return abi.STATUS_INVALID_PARAMETER if dev_addr == 0_u64 || arg == 0_u64

  adp_addr = Mem.volatile_read_u64(dev_addr + Mem.offset_of[adp.HeliosKmdDevice, :adapter_addr]())
  return abi.STATUS_INVALID_PARAMETER if adp_addr == 0_u64

  # DXGKARG_OPENALLOCATION: NumAllocations(+0), pOpenAllocation(+8), pPrivateDriverData(+16), PrivateDriverDataSize(+24), Flags(+28)
  num = Mem.volatile_read_u32(arg + 0_u64)
  arr = Mem.volatile_read_u64(arg + 8_u64)
  return abi.STATUS_INVALID_PARAMETER if num == 0_u32 || arr == 0_u64

  # DXGK_OPENALLOCATIONINFO (x64, 32 B):
  #   hAllocation(+0, 32-bit D3DKMT_HANDLE), pPrivateDriverData(+8, CONST VOID* [IN] — read-only!),
  #   PrivateDriverDataSize(+16), hDeviceSpecificAllocation(+24, [OUT])
  mut i: UInt64 = 0_u64
  while i < num.to_u64
    item = arr + i * 32_u64
    kmt_h = Mem.volatile_read_u32(item + 0_u64)
    return abi.STATUS_INVALID_PARAMETER if kmt_h == 0_u32

    # Resolve 32-bit D3DKMT_HANDLE -> HeliosKmdAllocation* via WDDM 2.0 DxgkCbAcquireHandleData (+0x120)
    mut rel_buf: FixedArray[UInt64, 2] = FixedArray.filled(0_u64)
    a_addr = adp.dxgk_cb_acquire_alloc_handle(adp_addr, kmt_h, nt.ptr_to_u64(Mem.addr_of(rel_buf)))
    if a_addr == 0_u64
      adp.dxgk_cb_release_alloc_handle(adp_addr, nt.ptr_to_u64(Mem.addr_of(rel_buf)))
      return abi.STATUS_INVALID_PARAMETER
    end

    ctx_ref_addr = a_addr + Mem.offset_of[adp.HeliosKmdAllocation, :ref_state]() + Mem.offset_of[astate.AllocRefState, :ctx_refs]()
    cr = Mem.volatile_read_u32(ctx_ref_addr)
    Mem.volatile_write_u32(ctx_ref_addr, cr + 1_u32)
    adp.dxgk_cb_release_alloc_handle(adp_addr, nt.ptr_to_u64(Mem.addr_of(rel_buf)))
    Mem.volatile_write_u64(item + 24_u64, a_addr) # hDeviceSpecificAllocation [OUT]
    i += 1_u64
  end
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_close_allocation(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  _ = miniport_ctx
  arg = nt.ptr_to_u64(arg_ptr)
  return abi.STATUS_INVALID_PARAMETER if arg == 0_u64

  # DXGKARG_CLOSEALLOCATION: NumAllocations(+0), pOpenHandleList(+8)
  num = Mem.volatile_read_u32(arg + 0_u64)
  list = Mem.volatile_read_u64(arg + 8_u64)
  return abi.STATUS_SUCCESS if num == 0_u32 || list == 0_u64

  mut i: UInt64 = 0_u64
  while i < num.to_u64
    a_addr = Mem.volatile_read_u64(list + i * 8_u64)
    if a_addr != 0_u64
      ctx_ref_addr = a_addr + Mem.offset_of[adp.HeliosKmdAllocation, :ref_state]() + Mem.offset_of[astate.AllocRefState, :ctx_refs]()
      cr = Mem.volatile_read_u32(ctx_ref_addr)
      if cr > 0_u32
        Mem.volatile_write_u32(ctx_ref_addr, cr - 1_u32)
      end
    end
    i += 1_u64
  end
  abi.STATUS_SUCCESS
end

def destroy_allocation_list(adp_addr: UInt64, num: UInt32, list_addr: UInt64)
  return if num == 0_u32 || list_addr == 0_u64
  mut i: UInt64 = 0_u64
  while i < num.to_u64
    a_addr = Mem.volatile_read_u64(list_addr + i * 8_u64)
    if a_addr != 0_u64
      gid = Mem.volatile_read_u64(a_addr + Mem.offset_of[adp.HeliosKmdAllocation, :global_surf_id]())
      if gid != 0_u64 && adp_addr != 0_u64
        pay = wire.encode_surface_id(gid)
        _ = adp.adapter_send_wddm_cmd(adp_addr, wire.OP_WDDM_RELEASE_SHARED_SURFACE, 0_u16, 0_u64, pay, false)
      end
      trusted(reason: "frees kernel allocation object via ExFreePoolWithTag") do
        nt.kmd_free_pool(nt.u64_to_ptr(a_addr), abi.POOL_TAG_ALLOC)
      end
    end
    i += 1_u64
  end
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_destroy_allocation(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  arg = nt.ptr_to_u64(arg_ptr)
  return abi.STATUS_INVALID_PARAMETER if arg == 0_u64
  # DXGKARG_DESTROYALLOCATION: NumAllocations(+0), pAllocationList(+8), hResource(+16), Flags(+24)
  num = Mem.volatile_read_u32(arg + 0_u64)
  list = Mem.volatile_read_u64(arg + 8_u64)
  destroy_allocation_list(adp_addr, num, list)
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_destroy_allocation2(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  # DXGKARG_DESTROYALLOCATION2 shares exact prefix (NumAllocations +0, pAllocationList +8)
  ddi_destroy_allocation(miniport_ctx, arg_ptr)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_describe_allocation(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  _ = miniport_ctx
  arg = nt.ptr_to_u64(arg_ptr)
  return abi.STATUS_INVALID_PARAMETER if arg == 0_u64

  # DXGKARG_DESCRIBEALLOCATION: hAllocation(+0), Width(+8), Height(+12), Format(+16),
  #   MultisampleMethod(+20, 8B), RefreshRate(+28, 8B), PrivateDriverFormatAttribute(+36)
  a_addr = Mem.volatile_read_u64(arg + 0_u64)
  return abi.STATUS_INVALID_PARAMETER if a_addr == 0_u64

  umd = a_addr + Mem.offset_of[adp.HeliosKmdAllocation, :umd_data]()
  w = Mem.volatile_read_u32(umd + Mem.offset_of[abi.HeliosUmdPrivateDriverData, :width]())
  h = Mem.volatile_read_u32(umd + Mem.offset_of[abi.HeliosUmdPrivateDriverData, :height]())
  Mem.volatile_write_u32(arg + 8_u64, if w > 0_u32 then w else 64_u32 end)
  Mem.volatile_write_u32(arg + 12_u64, if h > 0_u32 then h else 64_u32 end)
  Mem.volatile_write_u32(arg + 16_u64, abi.D3DDDIFMT_A8R8G8B8)
  Mem.volatile_write_u32(arg + 28_u64, 60000_u32)
  Mem.volatile_write_u32(arg + 32_u64, 1000_u32)
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_update_allocation_property(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  _ = (miniport_ctx, arg_ptr)
  abi.STATUS_SUCCESS
end

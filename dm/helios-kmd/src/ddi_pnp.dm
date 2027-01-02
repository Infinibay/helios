# Helios KMD — Category A Callbacks: PnP, Power, MSI-X ISR/DPC, EDID, BSOD & Node Metadata
# Owns:    All 23 Category A callbacks (AddDevice..CalibrateGpuClock), BAR0/BAR2/BAR4 mapping,
#          SHM Superblock verification, MSI-X Vec 0..3 ISR + DPC coalescing + passive hotplug worker,
#          and BAR0 SystemDisplayEnable / SystemDisplayWrite BSOD fallback.
# Flow:    dxgkrnl.sys -> DriverInitializationData -> ddi_pnp -> adapter / nt_ffi / vidpn_math
# Failure: returns strict NTSTATUS codes; never panics or allocates on ISR/DPC/BSOD paths

module HeliosKmdDdiPnp
freestanding
no_alloc

import wddm_abi as abi
import gpuva as gpuva
import shm_wire as wire
import sync_irq as sync
import vidpn_math as vmath
import nt_ffi as nt
import adapter as adp

# ============================================================================
# 1. PCI CM_RESOURCE_LIST Parser (BAR0=16MiB FB, BAR2=64KiB Regs, BAR4+5=SHM)
# ============================================================================

# CM_RESOURCE_LIST x64 layout:
#   Count: u32 (0x00)
#   List[0].InterfaceType: u32 (0x04), BusNumber: u32 (0x08)
#   List[0].PartialResourceList: Version u16 (0x0C), Revision u16 (0x0E), Count u32 (0x10)
#   PartialDescriptors[i] starts at 0x14, stride = 20 B:
#     Type: u8 (+0), ShareDisposition: u8 (+1), Flags: u16 (+2), Start: u64 (+4), Length: u32 (+12)
#   CmResourceTypeMemory = 3, CmResourceTypeMemoryLarge = 7 (Flags 0x0200=<<8, 0x0400=<<16, 0x0800=<<32)
def parse_pci_bar_resources(adp_addr: UInt64, res_list_ptr: RawPtr)
  base = trusted(reason: "reads CM_RESOURCE_LIST base address from DxgkDdiStartDevice") do
    nt.ptr_to_u64(res_list_ptr)
  end
  return if base == 0_u64
  list_count = Mem.volatile_read_u32(base + 0_u64)
  return if list_count == 0_u32
  part_count = Mem.volatile_read_u32(base + 0x10_u64)
  lim = if part_count > 32_u32 then 32_u32 else part_count end

  mut i: UInt64 = 0_u64
  while i < lim.to_u64
    desc = base + 0x14_u64 + i * 20_u64
    rtype = Mem.volatile_read_u8(desc + 0_u64)
    flags = Mem.volatile_read_u16(desc + 2_u64)
    start_lo = Mem.volatile_read_u32(desc + 4_u64).to_u64
    start_hi = Mem.volatile_read_u32(desc + 8_u64).to_u64
    start_phys = start_lo | (start_hi << 32_u64)
    raw_len = Mem.volatile_read_u32(desc + 12_u64).to_u64

    mut mem_len: UInt64 = 0_u64
    if rtype == 3_u8
      mem_len = raw_len
    elsif rtype == 7_u8
      if (flags & 0x0200_u16) != 0_u16
        mem_len = raw_len << 8_u64
      elsif (flags & 0x0400_u16) != 0_u16
        mem_len = raw_len << 16_u64
      elsif (flags & 0x0800_u16) != 0_u16
        mem_len = raw_len << 32_u64
      else
        mem_len = raw_len
      end
    end

    if mem_len > 0_u64 && start_phys != 0_u64
      if mem_len == 0x10000_u64
        # BAR2: 64 KiB KMD Regs + Bochs/EDID + MSI-X
        Mem.volatile_write_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :bar2_phys](), start_phys)
        Mem.volatile_write_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :bar2_len](), mem_len)
      elsif mem_len >= 67108864_u64
        # BAR4+5: >= 64 MiB SHM (256 MiB..4 GiB)
        Mem.volatile_write_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :bar4_phys](), start_phys)
        Mem.volatile_write_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :bar4_len](), mem_len)
      elsif mem_len >= 1048576_u64
        # BAR0: 16 MiB Bochs/GOP/BSOD linear framebuffer
        Mem.volatile_write_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :bar0_phys](), start_phys)
        Mem.volatile_write_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :bar0_len](), mem_len)
      end
    end
    i += 1_u64
  end
end

def refresh_edid_and_preferred_mode(adp_addr: UInt64)
  bar2 = Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :bar2_va]())
  mut pref_w: UInt32 = vmath.DEFAULT_WIDTH
  mut pref_h: UInt32 = vmath.DEFAULT_HEIGHT

  if bar2 != 0_u64
    magic = adp.bar2_read32(adp_addr, abi.REG_MAGIC)
    if magic == abi.HELIOS_GPU_MAGIC
      rw = adp.bar2_read32(adp_addr, abi.REG_DISPLAY_WIDTH)
      rh = adp.bar2_read32(adp_addr, abi.REG_DISPLAY_HEIGHT)
      if vmath.display_dims_valid?(rw, rh)
        pref_w = rw
        pref_h = rh
      end
    end
    # Try reading 128-byte EDID 1.3 from BAR2 + 0x0000
    mut edid_tmp: FixedArray[UInt8, 128] = FixedArray.filled(0_u8)
    mut i: UInt64 = 0_u64
    while i < 128_u64
      edid_tmp[i.to_size] = Mem.volatile_read_u8(bar2 + abi.BAR2_EDID_OFF + i)
      i += 1_u64
    end
    match vmath.parse_edid_preferred_mode(edid_tmp)
      when Some(m)
        pref_w = m.width
        pref_h = m.height
        edid_dst = adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :edid_data]()
        mut k: UInt64 = 0_u64
        while k < 128_u64
          Mem.volatile_write_u8(edid_dst + k, edid_tmp[k.to_size])
          k += 1_u64
        end
        Mem.volatile_write_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :edid_size](), 128_u32)
        Mem.volatile_write_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :preferred_width](), pref_w)
        Mem.volatile_write_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :preferred_height](), pref_h)
        return
      when None then ()
    end
  end

  # Fallback: synthesize valid checksummed 128B EDID 1.3 matching preferred mode
  fb_edid = vmath.build_fallback_edid_128(pref_w, pref_h)
  edid_dst = adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :edid_data]()
  mut k: UInt64 = 0_u64
  while k < 128_u64
    Mem.volatile_write_u8(edid_dst + k, fb_edid[k.to_size])
    k += 1_u64
  end
  Mem.volatile_write_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :edid_size](), 128_u32)
  Mem.volatile_write_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :preferred_width](), pref_w)
  Mem.volatile_write_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :preferred_height](), pref_h)
end

# Verifies "HLOS" ShmSuperblock in BAR4 and configures Q_KMD (Queue 0) & StatusBlock CL3.
def init_shm_superblock(adp_addr: UInt64)
  bar4_va = Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :bar4_va]())
  bar4_len = Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :bar4_len]())
  return if bar4_va == 0_u64 || bar4_len < 67108864_u64

  magic = Mem.volatile_read_u32(bar4_va + wire.SB_OFF_MAGIC)
  return if magic != wire.HELIOS_SHM_MAGIC_U32

  total_sz = Mem.volatile_read_u64(bar4_va + wire.SB_OFF_TOTAL_SHM_SIZE)
  eff_sz = if total_sz >= 67108864_u64 && total_sz <= bar4_len then total_sz else bar4_len end
  q_cnt = Mem.volatile_read_u32(bar4_va + wire.SB_OFF_QUEUE_COUNT)
  eff_qcnt = if q_cnt >= 2_u32 && q_cnt <= 64_u32 then q_cnt else 4_u32 end
  sb_off = Mem.volatile_read_u64(bar4_va + wire.SB_OFF_STATUS_BLOCK_OFFSET)
  qt_off = Mem.volatile_read_u64(bar4_va + wire.SB_OFF_QUEUE_TABLE_OFFSET)
  eff_sb = if sb_off == wire.STATUS_BLOCK_BASE then sb_off else wire.STATUS_BLOCK_BASE end
  eff_qt = if qt_off == wire.QUEUE_TABLE_BASE then qt_off else wire.QUEUE_TABLE_BASE end

  sb_va = bar4_va + eff_sb
  q0_va = bar4_va + eff_qt
  r_off = Mem.volatile_read_u64(q0_va + wire.QPC_OFF_CMD_RING_OFFSET)
  r_cap = Mem.volatile_read_u64(q0_va + wire.QPC_OFF_CMD_RING_CAP)
  c_off = Mem.volatile_read_u64(q0_va + wire.QPC_OFF_COMP_RING_OFFSET)
  c_cap = Mem.volatile_read_u64(q0_va + wire.QPC_OFF_COMP_RING_CAP)

  # Exclude KMD private Q0 cmd ring from user ESC_MAP_SHM_USER views!
  Mem.volatile_write_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :shm_total_size](), eff_sz)
  Mem.volatile_write_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :shm_queue_count](), eff_qcnt)
  Mem.volatile_write_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :shm_coherent_heap_off](), Mem.volatile_read_u64(bar4_va + wire.SB_OFF_COHERENT_HEAP_OFFSET))
  Mem.volatile_write_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :shm_coherent_heap_sz](), Mem.volatile_read_u64(bar4_va + wire.SB_OFF_COHERENT_HEAP_SIZE))
  Mem.volatile_write_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :shm_host_features](), Mem.volatile_read_u64(bar4_va + wire.SB_OFF_HOST_FEATURES))
  Mem.volatile_write_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :shm_session_epoch](), Mem.volatile_read_u64(bar4_va + wire.SB_OFF_SESSION_EPOCH))
  Mem.volatile_write_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :status_block_va](), sb_va)
  Mem.volatile_write_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :kmd_q_ctrl_va](), q0_va)
  Mem.volatile_write_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :kmd_ring_off](), r_off)
  Mem.volatile_write_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :kmd_ring_cap](), r_cap)
  Mem.volatile_write_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :kmd_comp_off](), c_off)
  Mem.volatile_write_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :kmd_comp_cap](), c_cap)
  Mem.volatile_write_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :kmd_sync_rpc_lock](), 0_u64)
  # Seed kmd_seq_counter from SHM Q0 produced_cmd_seq & drain stale CompRing bytes from any prior guest boot
  # so new-boot synchronous RPCs can never collide with leftover CompRing replies.
  prev_seq = Atomic.load_u64_acquire(q0_va + wire.QPC_OFF_PRODUCED_CMD_SEQ)
  Mem.volatile_write_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :kmd_seq_counter](), prev_seq)
  stale_comp_head = Atomic.load_u64_acquire(q0_va + wire.QPC_OFF_COMP_HEAD)
  Atomic.store_u64_release(q0_va + wire.QPC_OFF_COMP_TAIL, stale_comp_head)
  # Flat BAR4 SHM aperture [0..eff_sz) contains Superblock(0x0000), HostStatusBlock(0x1000),
  # QueueTable(0x2000), Queues 0..N-1, BulkArena, and CoherentHeap. Queue 0 exclusivity is enforced
  # by ESC_LEASE_SHM_QUEUE (which strictly forbids queue 0), so UMDs map [0..map_len) cleanly.
  Mem.volatile_write_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :kmd_priv_start](), 0_u64)
  Mem.volatile_write_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :kmd_priv_len](), 0_u64)

  # Read host VRAM hard limit from HostStatusBlock CL1 (clamped >= 2 GiB)
  raw_vram = Atomic.load_u64_acquire(sb_va + wire.HSB_OFF_VRAM_HARD_LIMIT_BYTES)
  Mem.volatile_write_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :host_vram_budget](), gpuva.effective_vram_budget(raw_vram))

  # Reset stale CL3 completed fences from any prior guest boot before arming IRQ latch
  adp.adapter_reset_hw_fences(adp_addr)

  # Complete guest Windows SHM handshake & arm coalesced fence IRQ latch
  Atomic.store_i32_release(bar4_va + wire.SB_OFF_GUEST_OS_KIND, wire.GUEST_OS_WINDOWS.to_i32)
  Atomic.store_i32_release(bar4_va + wire.SB_OFF_GUEST_STATE, wire.GUEST_STATE_ACTIVE.to_i32)
  Atomic.store_i32_release(sb_va + wire.HSB_OFF_KMD_IRQ_ARMED, 1_i32)
  Mem.volatile_write_u8(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :shm_ready](), 1_u8)

  # Synchronously reclaim ALL prior-boot guest contexts, shared surfaces, syncs, CUDA allocs, and VRAM
  # on helios-host BEFORE StartDevice returns (eliminates post-soft-reboot context/VRAM leaks!).
  pay_reclaim_all = wire.encode_reclaim_queue(wire.RECLAIM_ALL_VM_QUEUES_ID)
  _ = adp.adapter_call_wddm_rpc_u64(adp_addr, wire.OP_CTRL_DESTROY_CONTEXT, wire.RECLAIM_QUEUE_CONTEXT_ID, pay_reclaim_all)

  # Tell helios-host to reset its monotonic WDDM fence epoch for this new StartDevice session
  pay_rst0 = wire.encode_engine_control(0_u32, 0_u64)
  _ = adp.adapter_send_wddm_cmd(adp_addr, wire.OP_WDDM_RESET_ENGINE, 0_u16, 0_u64, pay_rst0, false)
  pay_rst1 = wire.encode_engine_control(1_u32, 0_u64)
  _ = adp.adapter_send_wddm_cmd(adp_addr, wire.OP_WDDM_RESET_ENGINE, 0_u16, 0_u64, pay_rst1, false)
end

# Passive-level work item for Vec 2 hotplug/resize (RFC-0003 KMD-03)
#[extern_c(no_unwind, system)]
pub trusted def hotplug_work_item_routine(dev_obj: RawPtr, ctx: RawPtr)
  _ = dev_obj
  adp_addr = nt.ptr_to_u64(ctx)
  return if adp_addr == 0_u64
  return if Mem.volatile_read_u8(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :started]()) == 0_u8

  refresh_edid_and_preferred_mode(adp_addr)
  mut cs = abi.DxgkChildStatus.new(status_type: abi.CHILD_STATUS_CONNECTION, child_uid: 0_u32, value: 1_u32)
  _ = adp.dxgk_cb_indicate_child_status(adp_addr, nt.ptr_to_u64(Mem.addr_of(cs)))
end

# ============================================================================
# 2. PnP Lifecycle Callbacks: AddDevice, StartDevice, StopDevice, RemoveDevice
# ============================================================================

#[extern_c(no_unwind, system)]
pub trusted def ddi_add_device(pdo: RawPtr, out_miniport_ctx: RawPtr) -> Int32
  return abi.STATUS_INVALID_PARAMETER if nt.ptr_to_u64(pdo) == 0_u64 || nt.ptr_to_u64(out_miniport_ctx) == 0_u64
  sz = Mem.size_of[adp.HeliosKmdAdapter]()
  mem_ptr = nt.kmd_alloc_zeroed(sz, abi.POOL_TAG_ADAPTER)
  adp_addr = nt.ptr_to_u64(mem_ptr)
  return abi.STATUS_INSUFFICIENT_RESOURCES if adp_addr == 0_u64

  Mem.volatile_write_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :pdo](), nt.ptr_to_u64(pdo))
  Mem.volatile_write_u8(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :source_visible](), 1_u8)
  Mem.volatile_write_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :preferred_width](), vmath.DEFAULT_WIDTH)
  Mem.volatile_write_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :preferred_height](), vmath.DEFAULT_HEIGHT)
  Mem.volatile_write_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :active_width](), vmath.DEFAULT_WIDTH)
  Mem.volatile_write_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :active_height](), vmath.DEFAULT_HEIGHT)
  Mem.volatile_write_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :active_stride](), vmath.DEFAULT_WIDTH * 4_u32)
  Mem.volatile_write_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :host_vram_budget](), gpuva.MIN_LOCAL_VRAM_BYTES)
  Mem.volatile_write_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :next_surf_gen](), 1_u32)
  Mem.volatile_write_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :next_proc_tag](), 1_u32)
  Mem.volatile_write_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :next_kmd_ctx_id](), 1_u32)
  Mem.volatile_write_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :next_std_surf_id](), 0x80000001_u64)

  # Reserve Queue 0 exclusively for KMD (marker 0xFFFFFFFF)
  Mem.volatile_write_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :queue_owner_proc](), 0xFFFFFFFF_u32)

  lock_addr = adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :kmd_spinlock]()
  # WDK x64 KeInitializeSpinLock is `*SpinLock = 0`
  Mem.volatile_write_u64(lock_addr, 0_u64)
  trusted(reason: "allocates hotplug IO_WORKITEM at PASSIVE_LEVEL") do
    wi = nt.ntoskrnl.io_allocate_work_item(pdo)
    Mem.volatile_write_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :hotplug_work_item](), nt.ptr_to_u64(wi))
  end

  Mem.volatile_write_u64(nt.ptr_to_u64(out_miniport_ctx), adp_addr)
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_start_device(
  miniport_ctx: RawPtr,
  dxgk_start_info: RawPtr,
  dxgk_interface: RawPtr,
  out_num_sources: RawPtr,
  out_num_children: RawPtr
) -> Int32
  _ = dxgk_start_info
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  if_addr = nt.ptr_to_u64(dxgk_interface)
  if adp_addr == 0_u64 || if_addr == 0_u64 || nt.ptr_to_u64(out_num_sources) == 0_u64 || nt.ptr_to_u64(out_num_children) == 0_u64
    return abi.STATUS_INVALID_PARAMETER
  end

  # Copy DXGKRNL_INTERFACE safely bounded by reported interface Size
  dxgk_dst = adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :dxgk]()
  max_sz = Mem.size_of[abi.DxgkrnlInterface]()
  in_sz = Mem.volatile_read_u32(if_addr).to_u64
  copy_sz = if in_sz > 0_u64 && in_sz < max_sz then in_sz else max_sz end
  nt.zero_mem(dxgk_dst, max_sz)
  nt.copy_mem(dxgk_dst, if_addr, copy_sz)

  # Query device information (TranslatedResourceList) via DxgkCbGetDeviceInformation
  mut dev_info = abi.DxgkDeviceInfo.new(
    miniport_device_context: Ffi.null,
    physical_device_object: Ffi.null,
    device_registry_path: abi.UnicodeString.new(length: 0_u16, maximum_length: 0_u16, _pad: 0_u32, buffer: Ffi.null),
    translated_resource_list: Ffi.null,
    system_memory_size: 0_i64,
    highest_physical_address: 0_i64,
    agp_aperture_base: 0_i64,
    agp_aperture_size: 0_u64,
    docking_state: 0_u32,
    _pad: 0_u32
  )
  dev_h = Mem.volatile_read_u64(dxgk_dst + Mem.offset_of[abi.DxgkrnlInterface, :device_handle]())
  pfn_get_info = Mem.volatile_read_u64(dxgk_dst + Mem.offset_of[abi.DxgkrnlInterface, :dxgk_cb_get_device_information]())
  if dev_h != 0_u64 && pfn_get_info != 0_u64
    st = trusted(reason: "invokes DxgkCbGetDeviceInformation to retrieve PCI BAR translated resources") do
      Ffi.call_system[Int32](nt.u64_to_ptr(pfn_get_info), nt.u64_to_ptr(dev_h), Mem.addr_of(dev_info))
    end
    return st if !abi.nt_success?(st)
    parse_pci_bar_resources(adp_addr, dev_info.translated_resource_list)
  end

  # Acquire UEFI GOP / BasicDisplay POST framebuffer handoff if present
  pfn_post = Mem.volatile_read_u64(dxgk_dst + Mem.offset_of[abi.DxgkrnlInterface, :dxgk_cb_acquire_post_display_ownership]())
  if dev_h != 0_u64 && pfn_post != 0_u64
    post_dst = adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :post_display]()
    nt.zero_mem(post_dst, Mem.size_of[abi.DxgkDisplayInformation]())
    st_p = trusted(reason: "invokes DxgkCbAcquirePostDisplayOwnership during StartDevice") do
      Ffi.call_system[Int32](nt.u64_to_ptr(pfn_post), nt.u64_to_ptr(dev_h), nt.u64_to_ptr(post_dst))
    end
    if abi.nt_success?(st_p) && Mem.volatile_read_u32(post_dst) > 0_u32
      Mem.volatile_write_u8(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :has_post_info](), 1_u8)
    end
  end

  # Map BAR0 (Write-Combined BSOD/GOP FB), BAR2 (NonCached KMD Regs/EDID), BAR4 (MmCached WB SHM!)
  b0_phys = Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :bar0_phys]())
  b0_len = Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :bar0_len]())
  if b0_phys != 0_u64 && b0_len > 0_u64
    Mem.volatile_write_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :bar0_va](), nt.kmd_map_io_space(b0_phys.to_i64, b0_len, 2_u32))
  end

  b2_phys = Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :bar2_phys]())
  b2_len = Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :bar2_len]())
  if b2_phys != 0_u64 && b2_len > 0_u64
    Mem.volatile_write_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :bar2_va](), nt.kmd_map_io_space(b2_phys.to_i64, b2_len, 0_u32))
  end

  b4_phys = Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :bar4_phys]())
  b4_len = Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :bar4_len]())
  if b4_phys != 0_u64 && b4_len > 0_u64
    Mem.volatile_write_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :bar4_va](), nt.kmd_map_io_space(b4_phys.to_i64, b4_len, 1_u32))
  end

  refresh_edid_and_preferred_mode(adp_addr)
  init_shm_superblock(adp_addr)

  # Unmask MSI-X Vec 0..3 interrupts on BAR2
  adp.bar2_write32(adp_addr, abi.REG_IRQ_MASK, abi.HELIOS_IRQ_ALL_MASK)
  Mem.volatile_write_u8(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :started](), 1_u8)
  Mem.volatile_write_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :power_state](), 1_u32) # PowerDeviceD0

  Mem.volatile_write_u32(nt.ptr_to_u64(out_num_sources), 1_u32)
  Mem.volatile_write_u32(nt.ptr_to_u64(out_num_children), 1_u32)
  abi.STATUS_SUCCESS
end

def unmap_all_bars(adp_addr: UInt64)
  adp.bar2_write32(adp_addr, abi.REG_VSYNC_ENABLE, 0_u32)
  adp.bar2_write32(adp_addr, abi.REG_IRQ_MASK, 0_u32)

  b4_va = Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :bar4_va]())
  b4_len = Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :bar4_len]())
  nt.kmd_unmap_io_space(b4_va, b4_len)
  Mem.volatile_write_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :bar4_va](), 0_u64)

  b2_va = Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :bar2_va]())
  b2_len = Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :bar2_len]())
  nt.kmd_unmap_io_space(b2_va, b2_len)
  Mem.volatile_write_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :bar2_va](), 0_u64)

  b0_va = Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :bar0_va]())
  b0_len = Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :bar0_len]())
  nt.kmd_unmap_io_space(b0_va, b0_len)
  Mem.volatile_write_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :bar0_va](), 0_u64)

  Mem.volatile_write_u8(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :shm_ready](), 0_u8)
  Mem.volatile_write_u8(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :started](), 0_u8)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_stop_device(miniport_ctx: RawPtr) -> Int32
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  if adp_addr != 0_u64
    unmap_all_bars(adp_addr)
  end
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_remove_device(miniport_ctx: RawPtr) -> Int32
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  if adp_addr != 0_u64
    unmap_all_bars(adp_addr)
    wi = Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :hotplug_work_item]())
    if wi != 0_u64
      trusted(reason: "frees IO_WORKITEM during RemoveDevice") do
        nt.ntoskrnl.io_free_work_item(nt.u64_to_ptr(wi))
      end
      Mem.volatile_write_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :hotplug_work_item](), 0_u64)
    end
    nt.kmd_free_pool(miniport_ctx, abi.POOL_TAG_ADAPTER)
  end
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_stop_device_and_release_post_display(
  miniport_ctx: RawPtr,
  target_id: UInt32,
  out_display_info: RawPtr
) -> Int32
  _ = target_id
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  dst = nt.ptr_to_u64(out_display_info)
  if dst != 0_u64
    sz = Mem.size_of[abi.DxgkDisplayInformation]()
    if adp_addr != 0_u64 && Mem.volatile_read_u8(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :has_post_info]()) != 0_u8
      nt.copy_mem(dst, adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :post_display](), sz)
      Mem.volatile_write_u32(dst + Mem.offset_of[abi.DxgkDisplayInformation, :target_id](), 0_u32)
    else
      nt.zero_mem(dst, sz)
      if adp_addr != 0_u64
        w = Mem.volatile_read_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :active_width]())
        h = Mem.volatile_read_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :active_height]())
        b0 = Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :bar0_phys]())
        Mem.volatile_write_u32(dst + 0_u64, w)
        Mem.volatile_write_u32(dst + 4_u64, h)
        Mem.volatile_write_u32(dst + 8_u64, w * 4_u32)
        Mem.volatile_write_u32(dst + 12_u64, abi.D3DDDIFMT_A8R8G8B8)
        Mem.volatile_write_u64(dst + 16_u64, b0)
      end
    end
  end
  ddi_stop_device(miniport_ctx)
end

# ============================================================================
# 3. MSI-X Vec 0..3 ISR (DIRQL) & DPC Routine (DISPATCH_LEVEL)
# ============================================================================

#[extern_c(no_unwind, system)]
pub trusted def ddi_interrupt_routine(miniport_ctx: RawPtr, message_number: UInt32) -> UInt8
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  return 0_u8 if adp_addr == 0_u64
  return 0_u8 if Mem.volatile_read_u8(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :started]()) == 0_u8

  irq_status = adp.bar2_read32(adp_addr, abi.REG_IRQ_STATUS)
  # Also synthesize vec bit for edge-triggered MSI-X vector delivery
  mut bits = irq_status
  if message_number == abi.HELIOS_VEC_VSYNC
    bits = bits | abi.HELIOS_IRQ_VSYNC
  elsif message_number == abi.HELIOS_VEC_FENCE
    bits = bits | abi.HELIOS_IRQ_FENCE
  elsif message_number == abi.HELIOS_VEC_RESIZE
    bits = bits | abi.HELIOS_IRQ_RESIZE
  elsif message_number == abi.HELIOS_VEC_ASYNC_ERR
    bits = bits | abi.HELIOS_IRQ_ASYNC_ERR
  end
  return 0_u8 if bits == 0_u32

  # RW1C acknowledge observed bits on BAR2
  if irq_status != 0_u32
    adp.bar2_write32(adp_addr, abi.REG_IRQ_STATUS, irq_status)
  end

  notify_buf = adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :isr_notify_buf]()
  mut need_dpc = false

  # Vec 0: 60 Hz VSync -> DXGK_INTERRUPT_CRTC_VSYNC strictly at DIRQL
  # Must populate CrtcVsync.PhysicalAddress (+16) so dxgkrnl retires pending VSync flips (prevents TDR 0x116!).
  if (bits & abi.HELIOS_IRQ_VSYNC) != 0_u32
    seq_lo = adp.bar2_read32(adp_addr, abi.REG_VSYNC_SEQ_LO).to_u64
    seq_hi = adp.bar2_read32(adp_addr, abi.REG_VSYNC_SEQ_HI).to_u64
    Mem.volatile_write_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :last_vsync_seq](), seq_lo | (seq_hi << 32_u64))
    prim_phys = Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :active_primary_phys_addr]())
    nt.zero_mem(notify_buf, 160_u64)
    Mem.volatile_write_u32(notify_buf + 0_u64, abi.DXGK_INTERRUPT_CRTC_VSYNC)
    Mem.volatile_write_u32(notify_buf + 8_u64, 0_u32)       # VidPnTargetId = 0
    Mem.volatile_write_u64(notify_buf + 16_u64, prim_phys)  # CrtcVsync.PhysicalAddress
    Mem.volatile_write_u32(notify_buf + 24_u64, 0_u32)      # PhysicalAdapterIndex = 0
    adp.dxgk_cb_notify_interrupt(adp_addr, notify_buf)
    need_dpc = true
  end

  # Helper logic for notifying completed DMA fences & pending preemptions on Node 0 and Node 1
  # Runs on BOTH HELIOS_IRQ_FENCE and HELIOS_IRQ_VSYNC (handles shared Vector 0 delivery cleanly!)
  if (bits & (abi.HELIOS_IRQ_FENCE | abi.HELIOS_IRQ_VSYNC)) != 0_u32
    mut pass: UInt32 = 0_u32
    while pass < 2_u32
      # Node 0 (3D)
      sub0 = adp.adapter_read_submitted_fence(adp_addr, 0_u32)
      hw0_raw = adp.adapter_read_hw_fence(adp_addr, 0_u32)
      hw0 = sync.clamp_hw_fence_to_submitted(hw0_raw, sub0)
      prev0 = adp.adapter_read_completed_fence(adp_addr, 0_u32)
      if hw0 > prev0
        adp.adapter_write_completed_fence(adp_addr, 0_u32, hw0)
        nt.zero_mem(notify_buf, 160_u64)
        Mem.volatile_write_u32(notify_buf + 0_u64, abi.DXGK_INTERRUPT_DMA_COMPLETED)
        Mem.volatile_write_u32(notify_buf + 8_u64, hw0.to_u32) # SubmissionFenceId
        Mem.volatile_write_u32(notify_buf + 12_u64, 0_u32)     # NodeOrdinal = 0
        adp.dxgk_cb_notify_interrupt(adp_addr, notify_buf)
        need_dpc = true
      end
      # Node 1 (Copy)
      sub1 = adp.adapter_read_submitted_fence(adp_addr, 1_u32)
      hw1_raw = adp.adapter_read_hw_fence(adp_addr, 1_u32)
      hw1 = sync.clamp_hw_fence_to_submitted(hw1_raw, sub1)
      prev1 = adp.adapter_read_completed_fence(adp_addr, 1_u32)
      if hw1 > prev1
        adp.adapter_write_completed_fence(adp_addr, 1_u32, hw1)
        nt.zero_mem(notify_buf, 160_u64)
        Mem.volatile_write_u32(notify_buf + 0_u64, abi.DXGK_INTERRUPT_DMA_COMPLETED)
        Mem.volatile_write_u32(notify_buf + 8_u64, hw1.to_u32) # SubmissionFenceId
        Mem.volatile_write_u32(notify_buf + 12_u64, 1_u32)     # NodeOrdinal = 1
        adp.dxgk_cb_notify_interrupt(adp_addr, notify_buf)
        need_dpc = true
      end

      # Complete any pending PreemptCommand requests via DXGK_INTERRUPT_DMA_PREEMPTED
      pmask_addr = adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :preempt_pending_mask]()
      pmask = Atomic.load_i32_acquire(pmask_addr).to_u32
      if pmask != 0_u32
        Atomic.store_i32_release(pmask_addr, 0_i32)
        if (pmask & 1_u32) != 0_u32
          pf0 = Mem.volatile_read_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :pending_preempt_fence_0]())
          comp0 = adp.adapter_read_completed_fence(adp_addr, 0_u32).to_u32
          nt.zero_mem(notify_buf, 160_u64)
          Mem.volatile_write_u32(notify_buf + 0_u64, abi.DXGK_INTERRUPT_DMA_PREEMPTED)
          Mem.volatile_write_u32(notify_buf + 8_u64, pf0)   # PreemptionFenceId
          Mem.volatile_write_u32(notify_buf + 12_u64, comp0) # LastCompletedFenceId
          Mem.volatile_write_u32(notify_buf + 16_u64, 0_u32) # NodeOrdinal = 0
          Mem.volatile_write_u32(notify_buf + 20_u64, 0_u32) # EngineOrdinal = 0
          adp.dxgk_cb_notify_interrupt(adp_addr, notify_buf)
          need_dpc = true
        end
        if (pmask & 2_u32) != 0_u32
          pf1 = Mem.volatile_read_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :pending_preempt_fence_1]())
          comp1 = adp.adapter_read_completed_fence(adp_addr, 1_u32).to_u32
          nt.zero_mem(notify_buf, 160_u64)
          Mem.volatile_write_u32(notify_buf + 0_u64, abi.DXGK_INTERRUPT_DMA_PREEMPTED)
          Mem.volatile_write_u32(notify_buf + 8_u64, pf1)   # PreemptionFenceId
          Mem.volatile_write_u32(notify_buf + 12_u64, comp1) # LastCompletedFenceId
          Mem.volatile_write_u32(notify_buf + 16_u64, 1_u32) # NodeOrdinal = 1
          Mem.volatile_write_u32(notify_buf + 20_u64, 0_u32) # EngineOrdinal = 0
          adp.dxgk_cb_notify_interrupt(adp_addr, notify_buf)
          need_dpc = true
        end
      end

      # Re-arm coalesced fence IRQ latch on pass 0, then rescan on pass 1 for zero lost wakeups
      if pass == 0_u32
        adp.adapter_rearm_fence_irq(adp_addr)
      end
      pass += 1_u32
    end
  end

  # Vec 2: Hotplug / Display Resize -> defer to DPC -> passive IO_WORKITEM
  if (bits & abi.HELIOS_IRQ_RESIZE) != 0_u32
    Atomic.store_i32_release(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :hotplug_pending](), 1_i32)
    need_dpc = true
  end

  # Vec 3: Async Error -> latch in pending_irq_bits for DPC
  if (bits & abi.HELIOS_IRQ_ASYNC_ERR) != 0_u32
    Atomic.store_i32_release(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :pending_irq_bits](), bits.to_i32)
    need_dpc = true
  end

  if need_dpc
    _ = adp.dxgk_cb_queue_dpc(adp_addr)
  end
  1_u8
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_dpc_routine(miniport_ctx: RawPtr)
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  return if adp_addr == 0_u64
  return if Mem.volatile_read_u8(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :started]()) == 0_u8

  # Flush dxgkrnl scheduler DPC completions
  adp.dxgk_cb_notify_dpc(adp_addr)

  # Queue passive-level hotplug/resize worker if Vec 2 fired
  hp_addr = adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :hotplug_pending]()
  if Atomic.cas_i32(hp_addr, 1_i32, 0_i32)
    wi = Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :hotplug_work_item]())
    if wi != 0_u64
      trusted(reason: "queues DelayedWorkQueue passive worker for display resize hotplug") do
        nt.ntoskrnl.io_queue_work_item(
          nt.u64_to_ptr(wi),
          Ffi.fn_addr(hotplug_work_item_routine),
          1_u32, # DelayedWorkQueue
          miniport_ctx
        )
      end
    end
  end

  # Re-arm coalesced fence IRQ latch (`kmd_irq_armed = 1`, release fence)
  adp.adapter_rearm_fence_irq(adp_addr)
end

# ============================================================================
# 4. Child Relations, Child Status, EDID Descriptor, Power, Misc & BSOD
# ============================================================================

#[extern_c(no_unwind, system)]
pub trusted def ddi_query_child_relations(miniport_ctx: RawPtr, child_rels: RawPtr, child_rels_size: UInt32) -> Int32
  _ = miniport_ctx
  dst = nt.ptr_to_u64(child_rels)
  desc_sz = Mem.size_of[abi.DxgkChildDescriptor]()
  return abi.STATUS_BUFFER_TOO_SMALL if dst == 0_u64 || child_rels_size.to_u64 < desc_sz * 2_u64

  nt.zero_mem(dst, child_rels_size.to_u64)
  Mem.volatile_write_u32(dst + 0_u64, abi.DXGK_CHILD_TYPE_VIDEO_OUTPUT)
  Mem.volatile_write_u32(dst + 4_u64, abi.D3DKMDT_VOT_DISPLAYPORT_EXTERNAL.to_u32)
  Mem.volatile_write_u32(dst + 8_u64, abi.D3DKMDT_MOA_NONE)
  Mem.volatile_write_u8(dst + 12_u64, 0_u8) # SupportsSdtvModes = FALSE
  Mem.volatile_write_u32(dst + 16_u64, abi.HPD_AWARENESS_INTERRUPTIBLE)
  Mem.volatile_write_u32(dst + 20_u64, 0_u32) # AcpiUid = 0
  Mem.volatile_write_u32(dst + 24_u64, 0_u32) # ChildUid = 0
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_query_child_status(miniport_ctx: RawPtr, child_status: RawPtr, non_destructive: UInt8) -> Int32
  _ = (miniport_ctx, non_destructive)
  cs = nt.ptr_to_u64(child_status)
  return abi.STATUS_INVALID_PARAMETER if cs == 0_u64
  uid = Mem.volatile_read_u32(cs + 4_u64)
  return abi.STATUS_INVALID_PARAMETER if uid != 0_u32

  stype = Mem.volatile_read_u32(cs + 0_u64)
  if stype == abi.CHILD_STATUS_CONNECTION
    Mem.volatile_write_u8(cs + 8_u64, 1_u8) # Connected = TRUE
    abi.STATUS_SUCCESS
  elsif stype == abi.CHILD_STATUS_ROTATION
    Mem.volatile_write_u8(cs + 8_u64, 0_u8) # Angle = 0
    abi.STATUS_SUCCESS
  else
    abi.STATUS_NOT_SUPPORTED
  end
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_query_device_descriptor(miniport_ctx: RawPtr, child_uid: UInt32, dev_desc: RawPtr) -> Int32
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  dd = nt.ptr_to_u64(dev_desc)
  return abi.STATUS_INVALID_PARAMETER if adp_addr == 0_u64 || child_uid != 0_u32 || dd == 0_u64

  buf = Mem.volatile_read_u64(dd + 8_u64)
  return abi.STATUS_INVALID_PARAMETER if buf == 0_u64

  edid_sz = Mem.volatile_read_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :edid_size]())
  return abi.STATUS_MONITOR_NO_DESCRIPTOR if edid_sz == 0_u32

  off = Mem.volatile_read_u32(dd + 0_u64)
  req_len = Mem.volatile_read_u32(dd + 4_u64)
  return abi.STATUS_MONITOR_NO_MORE_DESCRIPTOR_DATA if off >= edid_sz

  avail = edid_sz - off
  to_copy = if req_len < avail then req_len else avail end
  src = adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :edid_data]() + off.to_u64
  nt.copy_mem(buf, src, to_copy.to_u64)
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_set_power_state(miniport_ctx: RawPtr, device_uid: UInt32, power_state: UInt32, action_type: UInt32) -> Int32
  _ = (device_uid, action_type)
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  return abi.STATUS_INVALID_PARAMETER if adp_addr == 0_u64
  Mem.volatile_write_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :power_state](), power_state)
  if power_state == 1_u32
    # PowerDeviceD0: restore IRQ mask and VSync if enabled
    adp.bar2_write32(adp_addr, abi.REG_IRQ_MASK, abi.HELIOS_IRQ_ALL_MASK)
    if Mem.volatile_read_u8(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :vsync_enabled]()) != 0_u8
      adp.bar2_write32(adp_addr, abi.REG_VSYNC_ENABLE, 1_u32)
    end
  else
    # D3 sleep: quiesce VSync & mask IRQs cleanly
    adp.bar2_write32(adp_addr, abi.REG_VSYNC_ENABLE, 0_u32)
    adp.bar2_write32(adp_addr, abi.REG_IRQ_MASK, 0_u32)
  end
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_dispatch_io_request(miniport_ctx: RawPtr, vidpn_source_id: UInt32, vrp: RawPtr) -> Int32
  _ = (miniport_ctx, vidpn_source_id, vrp)
  abi.STATUS_NOT_SUPPORTED
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_notify_acpi_event(miniport_ctx: RawPtr, event_type: UInt32, event: UInt32, arg: RawPtr, out_flags: RawPtr) -> Int32
  _ = (miniport_ctx, event_type, event, arg, out_flags)
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_reset_device(miniport_ctx: RawPtr)
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  return if adp_addr == 0_u64
  adp.bar2_write32(adp_addr, abi.REG_RESET_ENGINE, 0xFFFFFFFF_u32)
end

#[extern_c(no_unwind, system)]
pub def ddi_unload
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_query_interface(miniport_ctx: RawPtr, query_if: RawPtr) -> Int32
  _ = (miniport_ctx, query_if)
  abi.STATUS_NOT_SUPPORTED
end

#[extern_c(no_unwind, system)]
pub def ddi_control_etw_logging(enable: UInt8, flags: UInt32, level: UInt8)
  _ = (enable, flags, level)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_notify_surprise_removal(miniport_ctx: RawPtr, removal_type: UInt32) -> Int32
  _ = removal_type
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  if adp_addr != 0_u64
    Mem.volatile_write_u8(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :started](), 0_u8)
  end
  abi.STATUS_SUCCESS
end

# ============================================================================
# 5. BSOD BAR0 Linear Framebuffer Fallback (SystemDisplayEnable / Write)
# ============================================================================

#[extern_c(no_unwind, system)]
pub trusted def ddi_system_display_enable(
  miniport_ctx: RawPtr,
  target_id: UInt32,
  flags: RawPtr,
  out_width: RawPtr,
  out_height: RawPtr,
  out_color_fmt: RawPtr
) -> Int32
  _ = (target_id, flags)
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  return abi.STATUS_UNSUCCESSFUL if adp_addr == 0_u64
  bar0 = Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :bar0_va]())
  bar0_len = Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :bar0_len]())
  return abi.STATUS_UNSUCCESSFUL if bar0 == 0_u64 || bar0_len < 1048576_u64

  mut w = Mem.volatile_read_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :active_width]())
  mut h = Mem.volatile_read_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :active_height]())
  if !vmath.display_dims_valid?(w, h) || vmath.primary_fb_bytes(w, h).to_u64 > bar0_len
    w = 1024_u32
    h = 768_u32
    Mem.volatile_write_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :active_width](), w)
    Mem.volatile_write_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :active_height](), h)
    Mem.volatile_write_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :active_stride](), w * 4_u32)
  end

  if nt.ptr_to_u64(out_width) != 0_u64
    Mem.volatile_write_u32(nt.ptr_to_u64(out_width), w)
  end
  if nt.ptr_to_u64(out_height) != 0_u64
    Mem.volatile_write_u32(nt.ptr_to_u64(out_height), h)
  end
  if nt.ptr_to_u64(out_color_fmt) != 0_u64
    Mem.volatile_write_u32(nt.ptr_to_u64(out_color_fmt), abi.D3DDDIFMT_A8R8G8B8)
  end
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_system_display_write(
  miniport_ctx: RawPtr,
  source: RawPtr,
  src_w: UInt32,
  src_h: UInt32,
  src_stride: UInt32,
  pos_x: UInt32,
  pos_y: UInt32
)
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  src_addr = nt.ptr_to_u64(source)
  return if adp_addr == 0_u64 || src_addr == 0_u64

  bar0 = Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :bar0_va]())
  bar0_len = Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :bar0_len]())
  fb_w = Mem.volatile_read_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :active_width]())
  fb_h = Mem.volatile_read_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :active_height]())
  return if bar0 == 0_u64 || !vmath.display_dims_valid?(fb_w, fb_h)

  fb_stride = vmath.primary_stride_bytes(fb_w)
  return if vmath.primary_fb_bytes(fb_w, fb_h).to_u64 > bar0_len

  clip = vmath.clip_blit_rect(pos_x, pos_y, src_w, src_h, fb_w, fb_h)
  return if !clip.valid

  row_bytes = clip.w.to_u64 * 4_u64
  mut y: UInt32 = 0_u32
  while y < clip.h
    s_row = src_addr + y.to_u64 * src_stride.to_u64
    d_off = vmath.fb_row_offset(clip.y + y, clip.x, fb_stride).to_u64
    if d_off + row_bytes <= bar0_len
      nt.copy_mem(bar0 + d_off, s_row, row_bytes)
    end
    y += 1_u32
  end
end

# ============================================================================
# 6. Node Metadata (Engine 0 = 3D "Helios 3D", Engine 1 = Copy "Helios Copy")
#    & CalibrateGpuClock (KMD-03)
# ============================================================================

#[extern_c(no_unwind, system)]
pub trusted def ddi_get_node_metadata(miniport_ctx: RawPtr, node_ordinal: UInt32, out_meta: RawPtr) -> Int32
  _ = miniport_ctx
  dst = nt.ptr_to_u64(out_meta)
  return abi.STATUS_INVALID_PARAMETER if dst == 0_u64 || !sync.valid_engine_node?(node_ordinal)

  # DXGK_NODEMETADATA: EngineType (u32, 0x00), FriendlyName (WCHAR[32], 0x04..0x43), Flags (u32, 0x44), GpuMmuSupported (u8, 0x48)
  nt.zero_mem(dst, 76_u64)
  if node_ordinal == 0_u32
    Mem.volatile_write_u32(dst + 0_u64, abi.DXGK_ENGINE_TYPE_3D)
    nt.write_wide_ascii(dst + 4_u64, 32_u64, "Helios 3D")
  else
    Mem.volatile_write_u32(dst + 0_u64, abi.DXGK_ENGINE_TYPE_COPY)
    nt.write_wide_ascii(dst + 4_u64, 32_u64, "Helios Copy")
  end
  Mem.volatile_write_u8(dst + 72_u64, 1_u8) # GpuMmuSupported = TRUE
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_calibrate_gpu_clock(miniport_ctx: RawPtr, node_ordinal: UInt32, engine_ordinal: UInt32, out_info: RawPtr) -> Int32
  _ = (miniport_ctx, engine_ordinal)
  dst = nt.ptr_to_u64(out_info)
  return abi.STATUS_INVALID_PARAMETER if dst == 0_u64 || !sync.valid_engine_node?(node_ordinal)

  mut freq: Int64 = 0_i64
  now = nt.query_qpc(nt.ptr_to_u64(Mem.addr_of(freq)))
  # DXGK_GPUCLOCKDATA: GpuFrequency (u64 +0), GpuClockCounter (u64 +8), CpuClockCounter (u64 +16), ErrorFlags (u32 +24)
  eff_freq = if freq > 0_i64 then freq.to_u64 else 10000000_u64 end
  Mem.volatile_write_u64(dst + 0_u64, eff_freq)
  Mem.volatile_write_u64(dst + 8_u64, now.to_u64)
  Mem.volatile_write_u64(dst + 16_u64, now.to_u64)
  Mem.volatile_write_u32(dst + 24_u64, 0_u32)
  abi.STATUS_SUCCESS
end

# Mandatory WDDM 2.0+ DDI stubs (required by Win11 dxgkrnl.sys for Version >= 0x5008)
#[extern_c(no_unwind, system)]
pub trusted def ddi_set_stable_power_state(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  _ = (miniport_ctx, arg_ptr)
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_format_history_buffer(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  _ = (miniport_ctx, arg_ptr)
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_set_display_private_driver_format(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  _ = (miniport_ctx, arg_ptr)
  abi.STATUS_SUCCESS
end

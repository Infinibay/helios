# Helios KMD — Pre-Allocated Adapter, Process, Device, Context & Allocation State (`freestanding no_alloc`)
# Owns:    HELIOS_KMD_ADAPTER (pre-allocated in AddDevice via NonPagedPoolNx 'HLKD'),
#          HELIOS_KMD_PROCESS ('HLDV'), HELIOS_KMD_DEVICE ('HLDV'), HELIOS_KMD_CONTEXT ('HLCX'),
#          HELIOS_KMD_ALLOCATION ('HLAL'), BAR2 MMIO + Doorbell helpers, and Q_KMD ring dispatch.
# Flow:    ddi_pnp, ddi_query, ddi_vidpn, ddi_memory, ddi_submit -> adapter
# Failure: returns null/false cleanly; zero pool allocations on Submit/Paging/Flip/ISR/DPC hot paths

module HeliosKmdAdapter
freestanding
no_alloc

import wddm_abi as abi
import gpuva as gpuva
import shm_wire as wire
import sync_irq as sync
import alloc_state as astate
import vidpn_math as vmath
import nt_ffi as nt

# ============================================================================
# 1. Per-Process, Per-Device, Per-Context & Per-Allocation Kernel Objects
# ============================================================================

#[repr(C)]
pub struct HeliosKmdProcess
  adapter_addr: UInt64
  h_dxgk_process: RawPtr
  proc_tag: UInt32
  root_pt_segment: UInt32
  root_pt_phys: UInt64
  root_pt_cpu_va: UInt64
  lease_summary: astate.ProcessLeaseSummary
  leased_queue_mask: UInt64
  context_ids: FixedArray[UInt64, 16]
  context_count: UInt32
  _pad: UInt32
end

#[repr(C)]
pub struct HeliosKmdDevice
  adapter_addr: UInt64
  h_dxgk_device: RawPtr
  h_kmd_process: RawPtr
  flags: UInt32
  _pad: UInt32
end

#[repr(C)]
pub struct HeliosKmdContext
  adapter_addr: UInt64
  device_addr: UInt64
  node_ordinal: UInt32
  engine_affinity: UInt32
  helios_context_id: UInt64
  last_submitted_fence: UInt64
  flags: UInt32
  _pad: UInt32
end

#[repr(C)]
pub struct HeliosKmdAllocation
  adapter_addr: UInt64
  global_surf_id: UInt64
  ref_state: astate.AllocRefState
  umd_data: abi.HeliosUmdPrivateDriverData
  preferred_segment: UInt32
  is_standard_surface: UInt8
  _pad: FixedArray[UInt8, 3]
end

# ============================================================================
# 2. Master Adapter Context (Pre-Allocated Once in DxgkDdiAddDevice)
# ============================================================================

#[repr(C)]
pub struct HeliosKmdAdapter
  pdo: RawPtr
  started: UInt8
  source_visible: UInt8
  vsync_enabled: UInt8
  has_post_info: UInt8
  power_state: UInt32

  dxgk: abi.DxgkrnlInterface
  post_display: abi.DxgkDisplayInformation

  # PCI 4859:0201 BAR0 (16 MiB BSOD/GOP FB), BAR2 (64 KiB Regs/EDID/MSI-X), BAR4+5 (SHM WB)
  bar0_phys: UInt64
  bar0_len: UInt64
  bar0_va: UInt64
  bar2_phys: UInt64
  bar2_len: UInt64
  bar2_va: UInt64
  bar4_phys: UInt64
  bar4_len: UInt64
  bar4_va: UInt64

  # Verified SHM geometry & Q_KMD (Queue 0)
  shm_ready: UInt8
  _pad_shm: FixedArray[UInt8, 3]
  shm_queue_count: UInt32
  shm_total_size: UInt64
  shm_coherent_heap_off: UInt64
  shm_coherent_heap_sz: UInt64
  shm_host_features: UInt64
  shm_session_epoch: UInt64
  kmd_priv_start: UInt64
  kmd_priv_len: UInt64
  kmd_q_ctrl_va: UInt64
  kmd_ring_off: UInt64
  kmd_ring_cap: UInt64
  kmd_comp_off: UInt64
  kmd_comp_cap: UInt64
  kmd_sync_rpc_lock: UInt64
  status_block_va: UInt64
  host_vram_budget: UInt64
  kmd_seq_counter: UInt64

  # Display, EDID & Scanout (Sole HPRS Desktop Owner 0xFFFF_0001)
  preferred_width: UInt32
  preferred_height: UInt32
  active_width: UInt32
  active_height: UInt32
  active_stride: UInt32
  edid_size: UInt32
  edid_data: FixedArray[UInt8, 128]
  active_primary_surf_id: UInt64
  active_primary_phys_addr: UInt64
  active_present_id: UInt64
  last_vsync_seq: UInt64
  last_vsync_ts: UInt64

  # Monotonic Fences, Coalesced IRQ & Per-Engine TDR (Engine 0=3D, Engine 1=Copy)
  engine0_fence: sync.EngineFenceState
  engine1_fence: sync.EngineFenceState
  engine0_tdr: sync.EngineTdrMachine
  engine1_tdr: sync.EngineTdrMachine
  last_completed_fence_0: UInt64
  last_completed_fence_1: UInt64
  last_submitted_fence_0: UInt64
  last_submitted_fence_1: UInt64
  pending_preempt_fence_0: UInt32
  pending_preempt_fence_1: UInt32
  preempt_pending_mask: UInt32
  _pad_preempt: UInt32
  pending_irq_bits: UInt32
  hotplug_pending: UInt32
  hotplug_work_item: RawPtr

  # Pre-allocated hot-path synchronization & ID counters
  kmd_spinlock: UInt64
  debug_mask: UInt32
  next_surf_gen: UInt32
  next_proc_tag: UInt32
  next_kmd_ctx_id: UInt32
  next_std_surf_id: UInt64

  # Pre-allocated Shadow Page Table (0 allocs at DISPATCH_LEVEL)
  shadow_pt: gpuva.ShadowPageTable

  # Pre-allocated queue & sync-slot ownership bitmaps/tables (0 allocs)
  queue_owner_proc: FixedArray[UInt32, 64]
  sync_slot_owner_proc: FixedArray[UInt32, 320]
  kmd_sync_slot_used: FixedArray[UInt8, 64]

  # Pre-allocated 160 B DXGKARGCB_NOTIFY_INTERRUPT_DATA scratch buffer for DIRQL ISR
  isr_notify_buf: FixedArray[UInt8, 160]
end

# ============================================================================
# 3. BAR2 MMIO, Doorbell & Q_KMD Helpers (Zero Heap Allocations)
# ============================================================================

pub def bar2_read32(adp_addr: UInt64, reg_off: UInt64) -> UInt32
  bar2 = Mem.volatile_read_u64(adp_addr + Mem.offset_of[HeliosKmdAdapter, :bar2_va]())
  return 0_u32 if bar2 == 0_u64 || !abi.kmd_mmio_access_valid?(reg_off, 4_u64)
  Mem.volatile_read_u32(bar2 + reg_off)
end

pub def bar2_write32(adp_addr: UInt64, reg_off: UInt64, val: UInt32)
  bar2 = Mem.volatile_read_u64(adp_addr + Mem.offset_of[HeliosKmdAdapter, :bar2_va]())
  return if bar2 == 0_u64 || !abi.kmd_mmio_access_valid?(reg_off, 4_u64)
  Mem.volatile_write_u32(bar2 + reg_off, val)
end

pub def ring_kmd_doorbell(adp_addr: UInt64, seq: UInt32)
  bar2_write32(adp_addr, abi.REG_KMD_DOORBELL, seq)
end

pub def ring_present_doorbell(adp_addr: UInt64, present_id: UInt32)
  bar2_write32(adp_addr, abi.REG_PRESENT_DOORBELL, present_id)
end

# Serialized lock-free enqueue to Q_KMD (Queue 0) + KVM_IOEVENTFD doorbell kick!
pub def adapter_send_wddm_cmd(
  adp_addr: UInt64,
  opcode: UInt16,
  flags: UInt16,
  context_id: UInt64,
  payload: wire.EncodedWddmPayload,
  use_present_db: Bool
) -> Bool
  return false if adp_addr == 0_u64 || nt.current_irql > 2_u8
  shm_ready = Mem.volatile_read_u8(adp_addr + Mem.offset_of[HeliosKmdAdapter, :shm_ready]())
  return false if shm_ready == 0_u8

  lock_addr = adp_addr + Mem.offset_of[HeliosKmdAdapter, :kmd_spinlock]()
  old_irql = trusted(reason: "serializing Q_KMD SPSC producer with adapter KSPIN_LOCK") do
    nt.ntoskrnl.ke_acquire_spin_lock_raise_to_dpc(nt.u64_to_ptr(lock_addr))
  end

  shm_va = Mem.volatile_read_u64(adp_addr + Mem.offset_of[HeliosKmdAdapter, :bar4_va]())
  shm_sz = Mem.volatile_read_u64(adp_addr + Mem.offset_of[HeliosKmdAdapter, :shm_total_size]())
  q_ctrl = Mem.volatile_read_u64(adp_addr + Mem.offset_of[HeliosKmdAdapter, :kmd_q_ctrl_va]())
  r_off = Mem.volatile_read_u64(adp_addr + Mem.offset_of[HeliosKmdAdapter, :kmd_ring_off]())
  r_cap = Mem.volatile_read_u64(adp_addr + Mem.offset_of[HeliosKmdAdapter, :kmd_ring_cap]())

  seq_addr = adp_addr + Mem.offset_of[HeliosKmdAdapter, :kmd_seq_counter]()
  seq = Mem.volatile_read_u64(seq_addr) + 1_u64
  Mem.volatile_write_u64(seq_addr, seq)

  ok = wire.shm_enqueue_kmd_packet(shm_va, shm_sz, q_ctrl, r_off, r_cap, opcode, flags, seq, context_id, payload)

  trusted(reason: "releasing adapter KSPIN_LOCK after Q_KMD packet enqueue") do
    nt.ntoskrnl.ke_release_spin_lock(nt.u64_to_ptr(lock_addr), old_irql)
  end

  if ok
    if use_present_db
      ring_present_doorbell(adp_addr, seq.to_u32)
    else
      ring_kmd_doorbell(adp_addr, seq.to_u32)
    end
  end
  ok
end

# Synchronous Q_KMD RPC returning host u64 payload (e.g. OP_WDDM_CREATE_STANDARD_SURFACE -> host SharedResourceTable gid).
# Must be called at PASSIVE_LEVEL; serializes CompRing consumption via kmd_sync_rpc_lock (0 allocs).
pub def adapter_call_wddm_rpc_u64(
  adp_addr: UInt64,
  opcode: UInt16,
  context_id: UInt64,
  payload: wire.EncodedWddmPayload
) -> UInt64
  return 0_u64 if adp_addr == 0_u64 || nt.current_irql != 0_u8
  shm_ready = Mem.volatile_read_u8(adp_addr + Mem.offset_of[HeliosKmdAdapter, :shm_ready]())
  return 0_u64 if shm_ready == 0_u8

  comp_off = Mem.volatile_read_u64(adp_addr + Mem.offset_of[HeliosKmdAdapter, :kmd_comp_off]())
  comp_cap = Mem.volatile_read_u64(adp_addr + Mem.offset_of[HeliosKmdAdapter, :kmd_comp_cap]())
  return 0_u64 if comp_cap < 65536_u64

  # Acquire PASSIVE_LEVEL sync-RPC serializer (bounded wait so we never deadlock on host outage)
  rpc_lock_addr = adp_addr + Mem.offset_of[HeliosKmdAdapter, :kmd_sync_rpc_lock]()
  mut acquired = false
  mut wait_lock: UInt32 = 0_u32
  while wait_lock < 10000_u32
    if Atomic.cas_u64(rpc_lock_addr, 0_u64, 1_u64)
      acquired = true
      break
    end
    nt.hal.ke_stall_execution_processor(10_u32)
    wait_lock += 1_u32
  end
  return 0_u64 if !acquired

  lock_addr = adp_addr + Mem.offset_of[HeliosKmdAdapter, :kmd_spinlock]()
  old_irql = trusted(reason: "serializing Q_KMD SPSC producer with adapter KSPIN_LOCK for sync RPC") do
    nt.ntoskrnl.ke_acquire_spin_lock_raise_to_dpc(nt.u64_to_ptr(lock_addr))
  end

  shm_va = Mem.volatile_read_u64(adp_addr + Mem.offset_of[HeliosKmdAdapter, :bar4_va]())
  shm_sz = Mem.volatile_read_u64(adp_addr + Mem.offset_of[HeliosKmdAdapter, :shm_total_size]())
  q_ctrl = Mem.volatile_read_u64(adp_addr + Mem.offset_of[HeliosKmdAdapter, :kmd_q_ctrl_va]())
  r_off = Mem.volatile_read_u64(adp_addr + Mem.offset_of[HeliosKmdAdapter, :kmd_ring_off]())
  r_cap = Mem.volatile_read_u64(adp_addr + Mem.offset_of[HeliosKmdAdapter, :kmd_ring_cap]())

  seq_addr = adp_addr + Mem.offset_of[HeliosKmdAdapter, :kmd_seq_counter]()
  seq = Mem.volatile_read_u64(seq_addr) + 1_u64
  Mem.volatile_write_u64(seq_addr, seq)

  ok = wire.shm_enqueue_kmd_packet(
    shm_va, shm_sz, q_ctrl, r_off, r_cap, opcode, wire.FLAG_SYNC_REPLY, seq, context_id, payload
  )

  trusted(reason: "releasing adapter KSPIN_LOCK after Q_KMD sync RPC enqueue") do
    nt.ntoskrnl.ke_release_spin_lock(nt.u64_to_ptr(lock_addr), old_irql)
  end

  if !ok
    Atomic.store_u64_release(rpc_lock_addr, 0_u64)
    return 0_u64
  end

  ring_kmd_doorbell(adp_addr, seq.to_u32)

  # Poll Q_KMD CompRing for matching seq reply (~50 us typical, 500 ms hard cap)
  mut result_val: UInt64 = 0_u64
  mut iter: UInt32 = 0_u32
  while iter < 50000_u32
    rep = wire.shm_try_pop_kmd_reply_u64(shm_va, shm_sz, q_ctrl, comp_off, comp_cap, seq)
    if rep.found
      if rep.rc == 0_i32
        result_val = rep.val
      end
      break
    end
    if iter >= 64_u32
      nt.hal.ke_stall_execution_processor(10_u32)
    end
    iter += 1_u32
  end

  Atomic.store_u64_release(rpc_lock_addr, 0_u64)
  result_val
end

# Reads CL3 HostStatusBlock monotonic completed fence for engine node 0 or 1.
pub def adapter_read_hw_fence(adp_addr: UInt64, node_ordinal: UInt32) -> UInt64
  sb = Mem.volatile_read_u64(adp_addr + Mem.offset_of[HeliosKmdAdapter, :status_block_va]())
  return 0_u64 if sb == 0_u64
  off = if node_ordinal == 1_u32 then wire.HSB_OFF_KMD_FENCE_NODE1_COMPLETED else wire.HSB_OFF_KMD_FENCE_COMPLETED end
  Atomic.load_u64_acquire(sb + off)
end

# Resets host CL3 completed fences & local KMD fence trackers on StartDevice / boot epoch change.
pub def adapter_reset_hw_fences(adp_addr: UInt64)
  return if adp_addr == 0_u64
  Mem.volatile_write_u64(adp_addr + Mem.offset_of[HeliosKmdAdapter, :last_completed_fence_0](), 0_u64)
  Mem.volatile_write_u64(adp_addr + Mem.offset_of[HeliosKmdAdapter, :last_completed_fence_1](), 0_u64)
  Mem.volatile_write_u64(adp_addr + Mem.offset_of[HeliosKmdAdapter, :last_submitted_fence_0](), 0_u64)
  Mem.volatile_write_u64(adp_addr + Mem.offset_of[HeliosKmdAdapter, :last_submitted_fence_1](), 0_u64)
  Mem.volatile_write_u32(adp_addr + Mem.offset_of[HeliosKmdAdapter, :pending_preempt_fence_0](), 0_u32)
  Mem.volatile_write_u32(adp_addr + Mem.offset_of[HeliosKmdAdapter, :pending_preempt_fence_1](), 0_u32)
  Atomic.store_i32_release(adp_addr + Mem.offset_of[HeliosKmdAdapter, :preempt_pending_mask](), 0_i32)
  sb = Mem.volatile_read_u64(adp_addr + Mem.offset_of[HeliosKmdAdapter, :status_block_va]())
  return if sb == 0_u64
  Atomic.store_u64_release(sb + wire.HSB_OFF_KMD_FENCE_COMPLETED, 0_u64)
  Atomic.store_u64_release(sb + wire.HSB_OFF_KMD_FENCE_NODE1_COMPLETED, 0_u64)
end

pub def adapter_record_submitted_fence(adp_addr: UInt64, node_ordinal: UInt32, fence_id: UInt64)
  return if adp_addr == 0_u64 || fence_id == 0_u64
  off = if node_ordinal == 1_u32
    Mem.offset_of[HeliosKmdAdapter, :last_submitted_fence_1]()
  else
    Mem.offset_of[HeliosKmdAdapter, :last_submitted_fence_0]()
  end
  Atomic.store_u64_release(adp_addr + off, fence_id)
end

pub def adapter_read_submitted_fence(adp_addr: UInt64, node_ordinal: UInt32) -> UInt64
  return 0_u64 if adp_addr == 0_u64
  off = if node_ordinal == 1_u32
    Mem.offset_of[HeliosKmdAdapter, :last_submitted_fence_1]()
  else
    Mem.offset_of[HeliosKmdAdapter, :last_submitted_fence_0]()
  end
  Atomic.load_u64_acquire(adp_addr + off)
end

pub def adapter_read_completed_fence(adp_addr: UInt64, node_ordinal: UInt32) -> UInt64
  return 0_u64 if adp_addr == 0_u64
  off = if node_ordinal == 1_u32
    Mem.offset_of[HeliosKmdAdapter, :last_completed_fence_1]()
  else
    Mem.offset_of[HeliosKmdAdapter, :last_completed_fence_0]()
  end
  Atomic.load_u64_acquire(adp_addr + off)
end

pub def adapter_write_completed_fence(adp_addr: UInt64, node_ordinal: UInt32, fence_id: UInt64)
  return if adp_addr == 0_u64
  off = if node_ordinal == 1_u32
    Mem.offset_of[HeliosKmdAdapter, :last_completed_fence_1]()
  else
    Mem.offset_of[HeliosKmdAdapter, :last_completed_fence_0]()
  end
  Atomic.store_u64_release(adp_addr + off, fence_id)
end

# Re-arms CL3 `kmd_irq_armed = 1` with release ordering (no-lost-wakeup protocol).
pub def adapter_rearm_fence_irq(adp_addr: UInt64)
  sb = Mem.volatile_read_u64(adp_addr + Mem.offset_of[HeliosKmdAdapter, :status_block_va]())
  return if sb == 0_u64
  Atomic.store_i32_release(sb + wire.HSB_OFF_KMD_IRQ_ARMED, 1_i32)
end

# Updates CL3 active primary surface ID & present ID for HPRS / diagnostics L3-WDDM-01.
pub def adapter_publish_active_primary(adp_addr: UInt64, global_surf_id: UInt64, present_id: UInt64)
  Mem.volatile_write_u64(adp_addr + Mem.offset_of[HeliosKmdAdapter, :active_primary_surf_id](), global_surf_id)
  Mem.volatile_write_u64(adp_addr + Mem.offset_of[HeliosKmdAdapter, :active_present_id](), present_id)
  sb = Mem.volatile_read_u64(adp_addr + Mem.offset_of[HeliosKmdAdapter, :status_block_va]())
  return if sb == 0_u64
  Atomic.store_i32_release(sb + wire.HSB_OFF_KMD_ACTIVE_PRIMARY_SURF, global_surf_id.to_u32.to_i32)
  Atomic.store_u64_release(sb + wire.HSB_OFF_KMD_ACTIVE_PRESENT_ID, present_id)
end

# Allocates next monotonic KMD sync slot from disjoint [320..383] range.
pub def adapter_alloc_kmd_sync_slot(adp_addr: UInt64) -> UInt16
  arr_base = adp_addr + Mem.offset_of[HeliosKmdAdapter, :kmd_sync_slot_used]()
  mut i: UInt64 = 0_u64
  while i < 64_u64
    if Mem.volatile_read_u8(arr_base + i) == 0_u8
      Mem.volatile_write_u8(arr_base + i, 1_u8)
      return (wire.SYNC_SLOT_KMD_START.to_u64 + i).to_u16
    end
    i += 1_u64
  end
  wire.SYNC_SLOT_NONE
end

pub def adapter_free_kmd_sync_slot(adp_addr: UInt64, slot: UInt16)
  return if wire.sync_slot_owner(slot) != 1_u8
  idx = (slot - wire.SYNC_SLOT_KMD_START).to_u64
  arr_base = adp_addr + Mem.offset_of[HeliosKmdAdapter, :kmd_sync_slot_used]()
  Mem.volatile_write_u8(arr_base + idx, 0_u8)
end

# ============================================================================
# 4. DXGKRNL Callback Invocation Helpers (Indirect Calls via DxgkrnlInterface)
# ============================================================================

pub def dxgk_cb_notify_interrupt(adp_addr: UInt64, notify_data_addr: UInt64)
  dxgk_off = adp_addr + Mem.offset_of[HeliosKmdAdapter, :dxgk]()
  dev_h = Mem.volatile_read_u64(dxgk_off + Mem.offset_of[abi.DxgkrnlInterface, :device_handle]())
  pfn = Mem.volatile_read_u64(dxgk_off + Mem.offset_of[abi.DxgkrnlInterface, :dxgk_cb_notify_interrupt]())
  return if dev_h == 0_u64 || pfn == 0_u64
  trusted(reason: "invokes DxgkCbNotifyInterrupt strictly at DIRQL") do
    _ = Ffi.call_system[UInt64](nt.u64_to_ptr(pfn), nt.u64_to_ptr(dev_h), nt.u64_to_ptr(notify_data_addr))
  end
end

pub def dxgk_cb_queue_dpc(adp_addr: UInt64) -> UInt8
  dxgk_off = adp_addr + Mem.offset_of[HeliosKmdAdapter, :dxgk]()
  dev_h = Mem.volatile_read_u64(dxgk_off + Mem.offset_of[abi.DxgkrnlInterface, :device_handle]())
  pfn = Mem.volatile_read_u64(dxgk_off + Mem.offset_of[abi.DxgkrnlInterface, :dxgk_cb_queue_dpc]())
  return 0_u8 if dev_h == 0_u64 || pfn == 0_u64
  trusted(reason: "invokes DxgkCbQueueDpc from ISR") do
    Ffi.call_system[UInt8](nt.u64_to_ptr(pfn), nt.u64_to_ptr(dev_h))
  end
end

pub def dxgk_cb_notify_dpc(adp_addr: UInt64)
  dxgk_off = adp_addr + Mem.offset_of[HeliosKmdAdapter, :dxgk]()
  dev_h = Mem.volatile_read_u64(dxgk_off + Mem.offset_of[abi.DxgkrnlInterface, :device_handle]())
  pfn = Mem.volatile_read_u64(dxgk_off + Mem.offset_of[abi.DxgkrnlInterface, :dxgk_cb_notify_dpc]())
  return if dev_h == 0_u64 || pfn == 0_u64
  trusted(reason: "invokes DxgkCbNotifyDpc at DISPATCH_LEVEL") do
    _ = Ffi.call_system[UInt64](nt.u64_to_ptr(pfn), nt.u64_to_ptr(dev_h))
  end
end

pub def dxgk_cb_indicate_child_status(adp_addr: UInt64, status_addr: UInt64) -> Int32
  dxgk_off = adp_addr + Mem.offset_of[HeliosKmdAdapter, :dxgk]()
  dev_h = Mem.volatile_read_u64(dxgk_off + Mem.offset_of[abi.DxgkrnlInterface, :device_handle]())
  pfn = Mem.volatile_read_u64(dxgk_off + Mem.offset_of[abi.DxgkrnlInterface, :dxgk_cb_indicate_child_status]())
  return abi.STATUS_UNSUCCESSFUL if dev_h == 0_u64 || pfn == 0_u64
  trusted(reason: "notifies dxgkrnl of display hotplug/resize event via DxgkCbIndicateChildStatus") do
    Ffi.call_system[Int32](nt.u64_to_ptr(pfn), nt.u64_to_ptr(dev_h), nt.u64_to_ptr(status_addr))
  end
end

pub trusted def dxgk_cb_query_vidpn_interface(adp_addr: UInt64, h_vidpn: RawPtr, out_if_ptr_addr: UInt64) -> Int32
  dxgk_off = adp_addr + Mem.offset_of[HeliosKmdAdapter, :dxgk]()
  pfn = Mem.volatile_read_u64(dxgk_off + Mem.offset_of[abi.DxgkrnlInterface, :dxgk_cb_query_vidpn_interface]())
  return abi.STATUS_UNSUCCESSFUL if pfn == 0_u64
  trusted(reason: "invokes DxgkCbQueryVidPnInterface V1") do
    Ffi.call_system[Int32](nt.u64_to_ptr(pfn), h_vidpn, abi.DXGK_VIDPN_INTERFACE_VERSION_V1, nt.u64_to_ptr(out_if_ptr_addr))
  end
end

# WDDM 2.0 mandatory handle resolution via DxgkCbAcquireHandleData (+0x120) /
# DxgkCbReleaseHandleData (+0x128). Win11 dxgkrnl.sys hard-rejects legacy
# DxgkCbGetHandleData (+0x68) from WDDM 2.0+ drivers ("WDDM2 driver calls WDDM1.x DDI!")
# by returning NULL on 100% of calls!
# `rel_buf_addr` must point to a 16-byte buffer (DXGKARGCB_RELEASEHANDLEDATA: [ReleaseHandle, Type]).
pub trusted def dxgk_cb_acquire_alloc_handle(adp_addr: UInt64, kmt_h: UInt32, rel_buf_addr: UInt64) -> UInt64
  return 0_u64 if adp_addr == 0_u64 || kmt_h == 0_u32 || rel_buf_addr == 0_u64
  dxgk_off = adp_addr + Mem.offset_of[HeliosKmdAdapter, :dxgk]()
  pfn_acq = Mem.volatile_read_u64(dxgk_off + Mem.offset_of[abi.DxgkrnlInterface, :dxgk_cb_acquire_handle_data]())
  mut hd_arg: FixedArray[UInt32, 4] = FixedArray.filled(0_u32)
  hd_arg[0] = kmt_h
  hd_arg[1] = 1_u32 # DXGK_HANDLE_ALLOCATION
  hd_arg[2] = 0_u32 # Flags = 0 (adapter-global handle)
  Mem.volatile_write_u64(rel_buf_addr + 0_u64, 0_u64)
  Mem.volatile_write_u64(rel_buf_addr + 8_u64, 1_u64) # Type = DXGK_HANDLE_ALLOCATION
  if pfn_acq != 0_u64
    p_obj = trusted(reason: "resolves 32-bit D3DKMT_HANDLE via WDDM 2.0 DxgkCbAcquireHandleData") do
      Ffi.call_system[RawPtr](nt.u64_to_ptr(pfn_acq), Mem.addr_of(hd_arg), nt.u64_to_ptr(rel_buf_addr))
    end
    return nt.ptr_to_u64(p_obj)
  end
  # Legacy fallback only if running on pre-WDDM 2.0 host without DxgkCbAcquireHandleData
  pfn_get = Mem.volatile_read_u64(dxgk_off + Mem.offset_of[abi.DxgkrnlInterface, :dxgk_cb_get_handle_data]())
  return 0_u64 if pfn_get == 0_u64
  p_obj = trusted(reason: "legacy fallback DxgkCbGetHandleData when DxgkCbAcquireHandleData is null") do
    Ffi.call_system[RawPtr](nt.u64_to_ptr(pfn_get), Mem.addr_of(hd_arg))
  end
  nt.ptr_to_u64(p_obj)
end

pub trusted def dxgk_cb_release_alloc_handle(adp_addr: UInt64, rel_buf_addr: UInt64)
  return if adp_addr == 0_u64 || rel_buf_addr == 0_u64
  rel_h = Mem.volatile_read_u64(rel_buf_addr + 0_u64)
  return if rel_h == 0_u64
  dxgk_off = adp_addr + Mem.offset_of[HeliosKmdAdapter, :dxgk]()
  pfn_rel = Mem.volatile_read_u64(dxgk_off + Mem.offset_of[abi.DxgkrnlInterface, :dxgk_cb_release_handle_data]())
  return if pfn_rel == 0_u64
  # Win64 ABI passes 16-byte by-value DXGKARGCB_RELEASEHANDLEDATA via pointer in RCX
  trusted(reason: "releases rundown lock acquired by DxgkCbAcquireHandleData via DxgkCbReleaseHandleData") do
    _ = Ffi.call_system[UInt64](nt.u64_to_ptr(pfn_rel), nt.u64_to_ptr(rel_buf_addr))
  end
  Mem.volatile_write_u64(rel_buf_addr + 0_u64, 0_u64)
end

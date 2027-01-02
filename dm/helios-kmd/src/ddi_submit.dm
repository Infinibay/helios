# Helios KMD — Categories E, F, G & H: SubmitVirtual, Fences, TDR, Present/HPRS & BSOD-Proof Escape
# Owns:    CreateDevice/DestroyDevice, CreateContext/DestroyContext, Render, Patch,
#          SubmitCommand, SubmitCommandVirtual (reads 48 B HeliosDmaPrivateData -> Q_KMD + Doorbell),
#          SignalMonitoredFence, PreemptCommand, CancelCommand, QueryCurrentFence,
#          QueryEngineStatus (mandatory for SupportPerEngineTDR!), QueryDependentEngineGroup,
#          ResetEngine, ResetFromTimeout, RestartFromTimeout, CollectDbgInfo,
#          Present, SetVidPnSourceAddress (sole HPRS 0xFFFF_0001 owner!), Pin/UnpinDirectFlipResources,
#          and BSOD-proof DxgkDdiEscape (ESC_MAP_SHM_USER via ZwOpenSection/ZwMapViewOfSection + leases).
# Flow:    dxgkrnl.sys -> ddi_submit -> adapter / shm_wire / sync_irq / alloc_state / nt_ffi
# Failure: strict header/bounds/IRQL validation returns NTSTATUS without BSOD or kernel disclosure

module HeliosKmdDdiSubmit
freestanding
no_alloc

import wddm_abi as abi
import gpuva as gpuva
import shm_wire as wire
import sync_irq as sync
import alloc_state as astate
import nt_ffi as nt
import adapter as adp
import ddi_memory as dmem

# ============================================================================
# 1. Category E: Device & Context Lifecycle (KMD-08)
# ============================================================================

#[extern_c(no_unwind, system)]
pub trusted def ddi_create_device(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  arg = nt.ptr_to_u64(arg_ptr)
  return abi.STATUS_INVALID_PARAMETER if adp_addr == 0_u64 || arg == 0_u64

  # DXGKARG_CREATEDEVICE: hDevice(+0 in/out), Flags(+8), pInfo(+16)
  h_dxgk_dev = Mem.volatile_read_u64(arg + 0_u64)
  flags = Mem.volatile_read_u32(arg + 8_u64)
  dev_ptr = nt.kmd_alloc_zeroed(Mem.size_of[adp.HeliosKmdDevice](), abi.POOL_TAG_DEVICE)
  d_addr = nt.ptr_to_u64(dev_ptr)
  return abi.STATUS_INSUFFICIENT_RESOURCES if d_addr == 0_u64

  Mem.volatile_write_u64(d_addr + Mem.offset_of[adp.HeliosKmdDevice, :adapter_addr](), adp_addr)
  Mem.volatile_write_u64(d_addr + Mem.offset_of[adp.HeliosKmdDevice, :h_dxgk_device](), h_dxgk_dev)
  Mem.volatile_write_u32(d_addr + Mem.offset_of[adp.HeliosKmdDevice, :flags](), flags)

  Mem.volatile_write_u64(arg + 0_u64, d_addr)
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_destroy_device(h_device: RawPtr) -> Int32
  if nt.ptr_to_u64(h_device) != 0_u64
    nt.kmd_free_pool(h_device, abi.POOL_TAG_DEVICE)
  end
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_create_context(h_device: RawPtr, arg_ptr: RawPtr) -> Int32
  dev_addr = nt.ptr_to_u64(h_device)
  arg = nt.ptr_to_u64(arg_ptr)
  return abi.STATUS_INVALID_PARAMETER if dev_addr == 0_u64 || arg == 0_u64

  adp_addr = Mem.volatile_read_u64(dev_addr + Mem.offset_of[adp.HeliosKmdDevice, :adapter_addr]())
  return abi.STATUS_INVALID_PARAMETER if adp_addr == 0_u64

  # DXGKARG_CREATECONTEXT:
  #   hContext(+0 out), NodeOrdinal(+8), EngineAffinity(+12), Flags(+16),
  #   pPrivateDriverData(+24), PrivateDriverDataSize(+32), ContextInfo(+36):
  #     DmaBufferSize(+36), DmaBufferSegmentSet(+40), DmaBufferPrivateDataSize(+44),
  #     AllocationListSize(+48), PatchLocationListSize(+52), Reserved(+56), Caps(+60 = 0x3C: bit0=NoPatchingRequired)
  node_ord = Mem.volatile_read_u32(arg + 8_u64)
  eng_aff = Mem.volatile_read_u32(arg + 12_u64)
  flags = Mem.volatile_read_u32(arg + 16_u64)

  ctx_ptr = nt.kmd_alloc_zeroed(Mem.size_of[adp.HeliosKmdContext](), abi.POOL_TAG_CONTEXT)
  c_addr = nt.ptr_to_u64(ctx_ptr)
  return abi.STATUS_INSUFFICIENT_RESOURCES if c_addr == 0_u64

  cid_slot = adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :next_kmd_ctx_id]()
  cid = Mem.volatile_read_u32(cid_slot)
  Mem.volatile_write_u32(cid_slot, cid + 1_u32)

  Mem.volatile_write_u64(c_addr + Mem.offset_of[adp.HeliosKmdContext, :adapter_addr](), adp_addr)
  Mem.volatile_write_u64(c_addr + Mem.offset_of[adp.HeliosKmdContext, :device_addr](), dev_addr)
  Mem.volatile_write_u32(c_addr + Mem.offset_of[adp.HeliosKmdContext, :node_ordinal](), if node_ord < 2_u32 then node_ord else 0_u32 end)
  Mem.volatile_write_u32(c_addr + Mem.offset_of[adp.HeliosKmdContext, :engine_affinity](), eng_aff)
  Mem.volatile_write_u64(c_addr + Mem.offset_of[adp.HeliosKmdContext, :helios_context_id](), cid.to_u64)
  Mem.volatile_write_u32(c_addr + Mem.offset_of[adp.HeliosKmdContext, :flags](), flags)

  Mem.volatile_write_u64(arg + 0_u64, c_addr)
  Mem.volatile_write_u32(arg + 36_u64, 65536_u32)  # DmaBufferSize
  Mem.volatile_write_u32(arg + 40_u64, 0x2_u32)    # DmaBufferSegmentSet = Segment 2 (Aperture)
  Mem.volatile_write_u32(arg + 44_u64, 1024_u32)   # DmaBufferPrivateDataSize >= 1024 (holds 48 B HeliosDmaPrivateData!)
  Mem.volatile_write_u32(arg + 48_u64, 64_u32)     # AllocationListSize
  Mem.volatile_write_u32(arg + 52_u64, 0_u32)      # PatchLocationListSize = 0 (NoPatchingRequired)
  Mem.volatile_write_u32(arg + 56_u64, 0_u32)      # Reserved = 0
  Mem.volatile_write_u32(arg + 60_u64, 1_u32)      # Caps (+0x3C): NoPatchingRequired = 1
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_destroy_context(h_context: RawPtr) -> Int32
  c_addr = nt.ptr_to_u64(h_context)
  if c_addr != 0_u64
    adp_addr = Mem.volatile_read_u64(c_addr + Mem.offset_of[adp.HeliosKmdContext, :adapter_addr]())
    cid = Mem.volatile_read_u64(c_addr + Mem.offset_of[adp.HeliosKmdContext, :helios_context_id]())
    if adp_addr != 0_u64 && cid != 0_u64
      pay = wire.encode_destroy_context(cid)
      _ = adp.adapter_send_wddm_cmd(adp_addr, wire.OP_CTRL_DESTROY_CONTEXT, 0_u16, cid, pay, false)
    end
    nt.kmd_free_pool(h_context, abi.POOL_TAG_CONTEXT)
  end
  abi.STATUS_SUCCESS
end

# ============================================================================
# 2. Category E & F: Render, Patch, SubmitCommandVirtual & Monitored Fences
# ============================================================================

#[extern_c(no_unwind, system)]
pub trusted def ddi_render(h_context: RawPtr, arg_ptr: RawPtr) -> Int32
  _ = h_context
  arg = nt.ptr_to_u64(arg_ptr)
  return abi.STATUS_INVALID_PARAMETER if arg == 0_u64
  # Copy up to 48 B HeliosDmaPrivateData from pCommand (if present) into pDmaBufferPrivateData
  # DXGKARG_RENDER: pCommand(+0), CommandLength(+8), pDmaBuffer(+16), DmaSize(+24),
  #   pDmaBufferPrivateData(+32), DmaBufferPrivateDataSize(+40)
  p_cmd = Mem.volatile_read_u64(arg + 0_u64)
  cmd_len = Mem.volatile_read_u32(arg + 8_u64)
  p_priv = Mem.volatile_read_u64(arg + 32_u64)
  priv_sz = Mem.volatile_read_u32(arg + 40_u64)
  token_sz = Mem.size_of[abi.HeliosDmaPrivateData]()
  if p_cmd != 0_u64 && cmd_len.to_u64 >= token_sz && p_priv != 0_u64 && priv_sz.to_u64 >= token_sz
    if Mem.volatile_read_u32(p_cmd) == abi.HELIOS_DMA_PRIVATE_DATA_MAGIC
      nt.copy_mem(p_priv, p_cmd, token_sz)
    end
  end
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_patch(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  _ = (miniport_ctx, arg_ptr)
  abi.STATUS_SUCCESS
end

# Shared hot-path DMA submission helper (0 pool allocations, DISPATCH_LEVEL safe!).
# Reads CPU-readable 48 B HeliosDmaPrivateData from `p_priv` and posts to Q_KMD + Doorbell!
def submit_dma_token_to_host(
  adp_addr: UInt64,
  node_ord: UInt32,
  fence_id: UInt64,
  p_priv: UInt64,
  priv_sz: UInt32
)
  mut host_sem_id: UInt64 = 0_u64
  mut target_val: UInt64 = 0_u64
  mut global_surf_id: UInt64 = 0_u64
  mut sync_slot: UInt16 = wire.SYNC_SLOT_NONE
  mut ctx_id: UInt64 = 0_u64
  mut dma_op: UInt32 = abi.HELIOS_DMA_OP_SUBMIT_BATCH
  mut dma_flags: UInt32 = 0_u32

  token_sz = Mem.size_of[abi.HeliosDmaPrivateData]() # 48 B
  if p_priv != 0_u64 && priv_sz.to_u64 >= token_sz
    if Mem.volatile_read_u32(p_priv + Mem.offset_of[abi.HeliosDmaPrivateData, :magic]()) == abi.HELIOS_DMA_PRIVATE_DATA_MAGIC &&
       Mem.volatile_read_u32(p_priv + Mem.offset_of[abi.HeliosDmaPrivateData, :version]()) == abi.HELIOS_DMA_PRIVATE_DATA_VERSION
      dma_op = Mem.volatile_read_u32(p_priv + Mem.offset_of[abi.HeliosDmaPrivateData, :opcode]())
      dma_flags = Mem.volatile_read_u32(p_priv + Mem.offset_of[abi.HeliosDmaPrivateData, :flags]())
      host_sem_id = Mem.volatile_read_u64(p_priv + Mem.offset_of[abi.HeliosDmaPrivateData, :host_sem_id]())
      target_val = Mem.volatile_read_u64(p_priv + Mem.offset_of[abi.HeliosDmaPrivateData, :target_val]())
      global_surf_id = Mem.volatile_read_u64(p_priv + Mem.offset_of[abi.HeliosDmaPrivateData, :global_surf_id]())
      raw_slot = Mem.volatile_read_u32(p_priv + Mem.offset_of[abi.HeliosDmaPrivateData, :sync_slot]())
      if raw_slot < 480_u32
        sync_slot = raw_slot.to_u16
      end
      ctx_id = Mem.volatile_read_u32(p_priv + Mem.offset_of[abi.HeliosDmaPrivateData, :context_id]()).to_u64
    end
  end

  eff_node = if node_ord < 2_u32 then node_ord else 0_u32 end
  adp.adapter_record_submitted_fence(adp_addr, eff_node, fence_id)
  if dma_op == abi.HELIOS_DMA_OP_PRESENT_PRIMARY && global_surf_id != 0_u64
    pid_addr = adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :active_present_id]()
    next_pid = Mem.volatile_read_u64(pid_addr) + 1_u64
    adp.adapter_publish_active_primary(adp_addr, global_surf_id, next_pid)
    mut extra_flags = wire.HPRS_PRESENT_FLAG_PERSISTENT_DESKTOP
    if (dma_flags & abi.HELIOS_DMA_FLAG_FLIP_IMMEDIATE) != 0_u32
      extra_flags = extra_flags | 1_u16
    end
    pay_p = wire.encode_present_primary(global_surf_id, next_pid, extra_flags)
    # Must remain async (wait_reply=false) inside DISPATCH_LEVEL SubmitCommand*: Q0 FIFO ordering
    # guarantees helios-host executes PRESENT_PRIMARY strictly before SUBMIT_DMA_BATCH below!
    _ = adp.adapter_send_wddm_cmd(adp_addr, wire.OP_WDDM_PRESENT_PRIMARY, wire.FLAG_END_OF_FRAME, ctx_id, pay_p, false)
  end

  pay = wire.encode_submit_dma_batch(eff_node, sync_slot, fence_id, host_sem_id, target_val)
  _ = adp.adapter_send_wddm_cmd(adp_addr, wire.OP_WDDM_SUBMIT_DMA_BATCH, 0_u16, ctx_id, pay, false)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_submit_command_virtual(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  arg = nt.ptr_to_u64(arg_ptr)
  return abi.STATUS_INVALID_PARAMETER if adp_addr == 0_u64 || arg == 0_u64

  p_priv = Mem.volatile_read_u64(arg + Mem.offset_of[abi.DXGKARG_SUBMITCOMMANDVIRTUAL, :pDmaBufferPrivateData]())
  priv_sz = Mem.volatile_read_u32(arg + Mem.offset_of[abi.DXGKARG_SUBMITCOMMANDVIRTUAL, :DmaBufferPrivateDataSize]())
  fence_id = Mem.volatile_read_u32(arg + Mem.offset_of[abi.DXGKARG_SUBMITCOMMANDVIRTUAL, :SubmissionFenceId]()).to_u64
  node_ord = Mem.volatile_read_u32(arg + Mem.offset_of[abi.DXGKARG_SUBMITCOMMANDVIRTUAL, :NodeOrdinal]())

  submit_dma_token_to_host(adp_addr, node_ord, fence_id, p_priv, priv_sz)
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_submit_command(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  arg = nt.ptr_to_u64(arg_ptr)
  return abi.STATUS_INVALID_PARAMETER if adp_addr == 0_u64 || arg == 0_u64

  # Exact WDK x64 DXGKARG_SUBMITCOMMAND offsets via #[repr(C)] struct:
  # pDmaBufferPrivateData(+0x28), DmaBufferPrivateDataSize(+0x30), SubmissionFenceId(+0x3C), NodeOrdinal(+0x58)
  p_priv = Mem.volatile_read_u64(arg + Mem.offset_of[abi.DXGKARG_SUBMITCOMMAND, :pDmaBufferPrivateData]())
  priv_sz = Mem.volatile_read_u32(arg + Mem.offset_of[abi.DXGKARG_SUBMITCOMMAND, :DmaBufferPrivateDataSize]())
  fence_id = Mem.volatile_read_u32(arg + Mem.offset_of[abi.DXGKARG_SUBMITCOMMAND, :SubmissionFenceId]()).to_u64
  node_ord = Mem.volatile_read_u32(arg + Mem.offset_of[abi.DXGKARG_SUBMITCOMMAND, :NodeOrdinal]())

  submit_dma_token_to_host(adp_addr, node_ord, fence_id, p_priv, priv_sz)
  abi.STATUS_SUCCESS
end

# WDK signature: DxgkDdiSignalMonitoredFence(IN_CONST_HANDLE hContext, INOUT_PDXGKARG_SIGNALMONITOREDFENCE pSignalMonitoredFence)
#[extern_c(no_unwind, system)]
pub trusted def ddi_signal_monitored_fence(h_context: RawPtr, arg_ptr: RawPtr) -> Int32
  c_addr = nt.ptr_to_u64(h_context)
  arg = nt.ptr_to_u64(arg_ptr)
  return abi.STATUS_INVALID_PARAMETER if c_addr == 0_u64 || arg == 0_u64

  adp_addr = Mem.volatile_read_u64(c_addr + Mem.offset_of[adp.HeliosKmdContext, :adapter_addr]())
  return abi.STATUS_INVALID_PARAMETER if adp_addr == 0_u64

  fence_gpu_va = Mem.volatile_read_u64(arg + Mem.offset_of[abi.DXGKARG_SIGNALMONITOREDFENCE, :MonitoredFenceGpuVa]())
  fence_val = Mem.volatile_read_u64(arg + Mem.offset_of[abi.DXGKARG_SIGNALMONITOREDFENCE, :MonitoredFenceValue]())
  fence_cpu_va = Mem.volatile_read_u64(arg + Mem.offset_of[abi.DXGKARG_SIGNALMONITOREDFENCE, :MonitoredFenceCpuVa]())

  target_cpu = if fence_cpu_va != 0_u64
    fence_cpu_va
  else
    dmem.shadow_pt_lookup_cpu_va(adp_addr, 0_u32, fence_gpu_va)
  end
  if target_cpu != 0_u64
    Atomic.store_u64_release(target_cpu, fence_val)
  end

  # IMPORTANT: Do NOT send OP_WDDM_SIGNAL_FENCE here! MonitoredFenceValue is a per-context
  # 64-bit fence in its own namespace; sending it as a node SubmissionFenceId clobbers
  # HostStatusBlock CL3 kmd_fence_completed and triggers BugCheck 0x119.
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_preempt_command(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  arg = nt.ptr_to_u64(arg_ptr)
  return abi.STATUS_INVALID_PARAMETER if adp_addr == 0_u64 || arg == 0_u64

  # DXGKARG_PREEMPTCOMMAND: PreemptionFenceId(+0), NodeOrdinal(+4), EngineOrdinal(+8)
  pfence = Mem.volatile_read_u32(arg + 0_u64).to_u64
  node_ord = Mem.volatile_read_u32(arg + 4_u64)
  eff_node = if node_ord < 2_u32 then node_ord else 0_u32 end
  if eff_node == 1_u32
    Mem.volatile_write_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :pending_preempt_fence_1](), pfence.to_u32)
  else
    Mem.volatile_write_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :pending_preempt_fence_0](), pfence.to_u32)
  end
  pmask_addr = adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :preempt_pending_mask]()
  old_pm = Atomic.load_i32_acquire(pmask_addr).to_u32
  Atomic.store_i32_release(pmask_addr, (old_pm | (1_u32 << eff_node)).to_i32)
  adp.adapter_rearm_fence_irq(adp_addr)
  pay = wire.encode_engine_control(eff_node, pfence)
  _ = adp.adapter_send_wddm_cmd(adp_addr, wire.OP_WDDM_PREEMPT_ENGINE, 0_u16, 0_u64, pay, false)
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_cancel_command(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  _ = (miniport_ctx, arg_ptr)
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_query_current_fence(miniport_ctx: RawPtr, out_fence_ptr: RawPtr) -> Int32
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  dst = nt.ptr_to_u64(out_fence_ptr)
  return abi.STATUS_INVALID_PARAMETER if adp_addr == 0_u64 || dst == 0_u64
  sub0 = adp.adapter_read_submitted_fence(adp_addr, 0_u32)
  f0_raw = adp.adapter_read_hw_fence(adp_addr, 0_u32)
  f0 = sync.clamp_hw_fence_to_submitted(f0_raw, sub0)
  Mem.volatile_write_u32(dst, f0.to_u32)
  abi.STATUS_SUCCESS
end

# Mandatory callback for SupportPerEngineTDR = TRUE (RFC-0003 KMD-08!)
#[extern_c(no_unwind, system)]
pub trusted def ddi_query_engine_status(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  arg = nt.ptr_to_u64(arg_ptr)
  return abi.STATUS_INVALID_PARAMETER if adp_addr == 0_u64 || arg == 0_u64
  # DXGKARG_QUERYENGINESTATUS: NodeOrdinal(+0), EngineOrdinal(+4), EngineStatus(+8: bit0=Responsive)
  node_ord = Mem.volatile_read_u32(arg + 0_u64)
  return abi.STATUS_INVALID_PARAMETER if !sync.valid_engine_node?(node_ord)
  Mem.volatile_write_u32(arg + 8_u64, 1_u32) # Responsive = 1
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_query_dependent_engine_group(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  _ = miniport_ctx
  arg = nt.ptr_to_u64(arg_ptr)
  return abi.STATUS_INVALID_PARAMETER if arg == 0_u64
  # DXGKARG_QUERYDEPENDENTENGINEGROUP: NodeOrdinal(+0), EngineOrdinal(+4), DependentNodeOrdinalMask(+8)
  node_ord = Mem.volatile_read_u32(arg + 0_u64)
  mask = if node_ord < 2_u32 then (1_u32 << node_ord) else 1_u32 end
  Mem.volatile_write_u32(arg + 8_u64, mask)
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_reset_engine(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  arg = nt.ptr_to_u64(arg_ptr)
  return abi.STATUS_INVALID_PARAMETER if adp_addr == 0_u64 || arg == 0_u64

  # DXGKARG_RESETENGINE: NodeOrdinal(+0), EngineOrdinal(+4), LastAbortedFenceId(+8 out)
  # WDK contract: LastAbortedFenceId MUST be <= last submitted fence on this node (never a stale SHM fence
  # from a previous boot, which triggers BugCheck 0x119 VIDEO_SCHEDULER_INTERNAL_ERROR Param1=0xA!).
  node_ord = Mem.volatile_read_u32(arg + 0_u64)
  eff_node = if node_ord < 2_u32 then node_ord else 0_u32 end
  sub_f = adp.adapter_read_submitted_fence(adp_addr, eff_node)
  comp_f = sync.clamp_hw_fence_to_submitted(adp.adapter_read_completed_fence(adp_addr, eff_node), sub_f)
  aborted_f = sync.compute_reset_aborted_fence(sub_f, comp_f)
  adp.adapter_write_completed_fence(adp_addr, eff_node, aborted_f)
  pay = wire.encode_engine_control(eff_node, aborted_f)
  _ = adp.adapter_send_wddm_cmd(adp_addr, wire.OP_WDDM_RESET_ENGINE, 0_u16, 0_u64, pay, false)
  adp.bar2_write32(adp_addr, abi.REG_RESET_ENGINE, 1_u32 << eff_node)
  adp.adapter_rearm_fence_irq(adp_addr)
  Mem.volatile_write_u32(arg + 8_u64, aborted_f.to_u32)
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_reset_from_timeout(miniport_ctx: RawPtr) -> Int32
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  return abi.STATUS_INVALID_PARAMETER if adp_addr == 0_u64
  adp.adapter_reset_hw_fences(adp_addr)
  adp.bar2_write32(adp_addr, abi.REG_RESET_ENGINE, 0x3_u32)
  pay0 = wire.encode_engine_control(0_u32, 0_u64)
  _ = adp.adapter_send_wddm_cmd(adp_addr, wire.OP_WDDM_RESET_ENGINE, 0_u16, 0_u64, pay0, false)
  pay1 = wire.encode_engine_control(1_u32, 0_u64)
  _ = adp.adapter_send_wddm_cmd(adp_addr, wire.OP_WDDM_RESET_ENGINE, 0_u16, 0_u64, pay1, false)
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_restart_from_timeout(miniport_ctx: RawPtr) -> Int32
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  return abi.STATUS_INVALID_PARAMETER if adp_addr == 0_u64
  adp.bar2_write32(adp_addr, abi.REG_IRQ_MASK, abi.HELIOS_IRQ_ALL_MASK)
  adp.adapter_rearm_fence_irq(adp_addr)
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_collect_dbg_info(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  arg = nt.ptr_to_u64(arg_ptr)
  return abi.STATUS_INVALID_PARAMETER if adp_addr == 0_u64 || arg == 0_u64
  # DXGKARG_COLLECTDBGINFO: Reason(+0), pBuffer(+8), BufferSize(+16), pExtension(+24)
  dst = Mem.volatile_read_u64(arg + 8_u64)
  bsz = Mem.volatile_read_u64(arg + 16_u64)
  sb = Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :status_block_va]())
  if dst != 0_u64 && sb != 0_u64 && bsz > 0_u64
    to_copy = if bsz < 256_u64 then bsz else 256_u64 end
    nt.copy_mem(dst, sb, to_copy) # Dump HostStatusBlock CL0..CL3 telemetry for TDR crash dumps
  end
  abi.STATUS_SUCCESS
end

# ============================================================================
# 3. Category H: Present, Sole HPRS Scanout Flip & DirectFlip Pinning (KMD-09)
# ============================================================================

# Validates a candidate kernel-mode HeliosKmdAllocation* belongs to `adp_addr` before reading its global_surf_id.
def read_alloc_global_surf_id(adp_addr: UInt64, alloc_addr: UInt64) -> UInt64
  return 0_u64 if alloc_addr < 0xFFFF800000000000_u64
  owner = Mem.volatile_read_u64(alloc_addr + Mem.offset_of[adp.HeliosKmdAllocation, :adapter_addr]())
  return 0_u64 if owner != adp_addr
  Mem.volatile_read_u64(alloc_addr + Mem.offset_of[adp.HeliosKmdAllocation, :global_surf_id]())
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_present(h_context: RawPtr, arg_ptr: RawPtr) -> Int32
  c_addr = nt.ptr_to_u64(h_context)
  arg = nt.ptr_to_u64(arg_ptr)
  return abi.STATUS_INVALID_PARAMETER if c_addr == 0_u64 || arg == 0_u64

  adp_addr = Mem.volatile_read_u64(c_addr + Mem.offset_of[adp.HeliosKmdContext, :adapter_addr]())
  return abi.STATUS_INVALID_PARAMETER if adp_addr == 0_u64

  # DXGKARG_PRESENT (verified against live Win11 26100 dxgkrnl.sys 0x140327cb0..0x140327db5):
  #   pDmaBuffer(+0), DmaSize(+8), pDmaBufferPrivateData(+16), DmaBufferPrivateDataSize(+24),
  #   pAllocationInfo(+32 = 0x20: 3 x 32B DXGK_PRESENTALLOCATIONINFO, [1]=SOURCE +0x20, [2]=DEST +0x40),
  #   Flags(+108 = 0x6C: bit0=Blt, bit2=Flip, bit3=FlipWithNoWait)
  p_priv = Mem.volatile_read_u64(arg + 16_u64)
  priv_sz = Mem.volatile_read_u32(arg + 24_u64)
  p_alloc_info = Mem.volatile_read_u64(arg + 32_u64)
  p_flags = Mem.volatile_read_u32(arg + 108_u64)
  token_sz = Mem.size_of[abi.HeliosDmaPrivateData]()

  mut surf_id: UInt64 = 0_u64
  # 1. Primary path (WDDM 2.0 pfnPresentCb): read DXGK_PRESENTALLOCATIONINFO[1=SOURCE].hDeviceSpecificAllocation
  if p_alloc_info != 0_u64
    src_alloc = Mem.volatile_read_u64(p_alloc_info + 32_u64)
    surf_id = read_alloc_global_surf_id(adp_addr, src_alloc)
    if surf_id == 0_u64
      dst_alloc = Mem.volatile_read_u64(p_alloc_info + 64_u64)
      surf_id = read_alloc_global_surf_id(adp_addr, dst_alloc)
    end
  end
  # 2. Optional DMA private token override
  if surf_id == 0_u64 && p_priv != 0_u64 && priv_sz.to_u64 >= token_sz &&
     Mem.volatile_read_u32(p_priv) == abi.HELIOS_DMA_PRIVATE_DATA_MAGIC
    tok_surf = Mem.volatile_read_u64(p_priv + Mem.offset_of[abi.HeliosDmaPrivateData, :global_surf_id]())
    if tok_surf != 0_u64 then surf_id = tok_surf end
  end
  # 3. Fallback to last active primary surface ID
  if surf_id == 0_u64
    surf_id = Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :active_primary_surf_id]())
  end

  if surf_id != 0_u64
    pid_addr = adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :active_present_id]()
    next_pid = Mem.volatile_read_u64(pid_addr) + 1_u64
    adp.adapter_publish_active_primary(adp_addr, surf_id, next_pid)
    mut extra_flags = wire.HPRS_PRESENT_FLAG_PERSISTENT_DESKTOP
    if (p_flags & 8_u32) != 0_u32
      extra_flags = extra_flags | 1_u16 # FlipWithNoWait -> immediate present hint
    end
    pay = wire.encode_present_primary(surf_id, next_pid, extra_flags)
    _ = adp.adapter_send_wddm_cmd(adp_addr, wire.OP_WDDM_PRESENT_PRIMARY, wire.FLAG_END_OF_FRAME, 0_u64, pay, true)
  end
  abi.STATUS_SUCCESS
end

# Sole HPRS Desktop Scanout Owner (0xFFFF_0001 + HPRS_PRESENT_FLAG_PERSISTENT_DESKTOP)!
#[extern_c(no_unwind, system)]
pub trusted def ddi_set_vidpn_source_address(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  arg = nt.ptr_to_u64(arg_ptr)
  return abi.STATUS_INVALID_PARAMETER if adp_addr == 0_u64 || arg == 0_u64

  # DXGKARG_SETVIDPNSOURCEADDRESS: VidPnSourceId(+0), PrimarySegment(+4), PrimaryAddress(+8),
  #   hAllocation(+16), ContextCount(+24), ..., Flags(+360)
  prim_phys = Mem.volatile_read_u64(arg + 8_u64)
  Mem.volatile_write_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :active_primary_phys_addr](), prim_phys)
  a_addr = Mem.volatile_read_u64(arg + 16_u64)
  mut gid = read_alloc_global_surf_id(adp_addr, a_addr)
  if gid == 0_u64
    gid = Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :active_primary_surf_id]())
  end

  pid_addr = adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :active_present_id]()
  next_pid = Mem.volatile_read_u64(pid_addr) + 1_u64
  adp.adapter_publish_active_primary(adp_addr, gid, next_pid)

  if gid != 0_u64 && nt.current_irql <= 2_u8
    pay = wire.encode_present_primary(gid, next_pid, wire.HPRS_PRESENT_FLAG_PERSISTENT_DESKTOP)
    _ = adp.adapter_send_wddm_cmd(adp_addr, wire.OP_WDDM_PRESENT_PRIMARY, wire.FLAG_END_OF_FRAME, 0_u64, pay, true)
  else
    # At DIRQL (> DISPATCH_LEVEL), KeAcquireSpinLockRaiseToDpc is illegal; HSB is already published above.
    adp.ring_present_doorbell(adp_addr, next_pid.to_u32)
  end
  abi.STATUS_SUCCESS
end

# Mandatory for SupportDirectFlip = TRUE (RFC-0003 KMD-09!)
#[extern_c(no_unwind, system)]
pub trusted def ddi_pin_direct_flip_resources(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  _ = miniport_ctx
  arg = nt.ptr_to_u64(arg_ptr)
  return abi.STATUS_INVALID_PARAMETER if arg == 0_u64
  # DXGKARG_PINDIRECTFLIPRESOURCES: ResourceCount(+0), ppResourceList(+8)
  cnt = Mem.volatile_read_u32(arg + 0_u64)
  list = Mem.volatile_read_u64(arg + 8_u64)
  return abi.STATUS_SUCCESS if cnt == 0_u32 || list == 0_u64
  mut i: UInt64 = 0_u64
  while i < cnt.to_u64
    a_addr = Mem.volatile_read_u64(list + i * 8_u64)
    if a_addr != 0_u64
      ref_off = a_addr + Mem.offset_of[adp.HeliosKmdAllocation, :ref_state]()
      pinned_off = ref_off + Mem.offset_of[astate.AllocRefState, :direct_flip_pinned]()
      refs_off = ref_off + Mem.offset_of[astate.AllocRefState, :kmd_refs]()
      if Mem.volatile_read_u8(pinned_off) == 0_u8
        Mem.volatile_write_u32(refs_off, Mem.volatile_read_u32(refs_off) + 1_u32)
        Mem.volatile_write_u8(pinned_off, 1_u8)
      end
    end
    i += 1_u64
  end
  abi.STATUS_SUCCESS
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_unpin_direct_flip_resources(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  _ = miniport_ctx
  arg = nt.ptr_to_u64(arg_ptr)
  return abi.STATUS_INVALID_PARAMETER if arg == 0_u64
  cnt = Mem.volatile_read_u32(arg + 0_u64)
  list = Mem.volatile_read_u64(arg + 8_u64)
  return abi.STATUS_SUCCESS if cnt == 0_u32 || list == 0_u64
  mut i: UInt64 = 0_u64
  while i < cnt.to_u64
    a_addr = Mem.volatile_read_u64(list + i * 8_u64)
    if a_addr != 0_u64
      ref_off = a_addr + Mem.offset_of[adp.HeliosKmdAllocation, :ref_state]()
      pinned_off = ref_off + Mem.offset_of[astate.AllocRefState, :direct_flip_pinned]()
      refs_off = ref_off + Mem.offset_of[astate.AllocRefState, :kmd_refs]()
      if Mem.volatile_read_u8(pinned_off) != 0_u8
        r = Mem.volatile_read_u32(refs_off)
        if r > 0_u32 then Mem.volatile_write_u32(refs_off, r - 1_u32) end
        Mem.volatile_write_u8(pinned_off, 0_u8)
      end
    end
    i += 1_u64
  end
  abi.STATUS_SUCCESS
end

# ============================================================================
# 4. Category G: BSOD-Proof DxgkDdiEscape Control-Plane IPC (KMD-10)
#    ESC_MAP_SHM_USER uses ZwOpenSection(\Device\PhysicalMemory, OBJ_KERNEL_HANDLE)
#    + ZwMapViewOfSection(NtCurrentProcess(), ViewUnmap, PAGE_READWRITE) + ZwClose.
#    NEVER uses MmMapLockedPagesSpecifyCache(UserMode)!
# ============================================================================

def handle_escape_map_shm_user(adp_addr: UInt64, buf: UInt64, buf_sz: UInt32) -> Int32
  req_sz = Mem.size_of[abi.HeliosKmdEscapeMapShm]().to_u32 # 64 B
  return abi.STATUS_INVALID_PARAMETER if buf_sz < req_sz

  bar4_phys = Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :bar4_phys]())
  total_shm = Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :shm_total_size]())
  kmd_priv_start = Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :kmd_priv_start]())
  kmd_priv_len = Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :kmd_priv_len]())
  return abi.STATUS_UNSUCCESSFUL if bar4_phys == 0_u64 || total_shm < 65536_u64 || total_shm > 4294967296_u64

  req_off = Mem.volatile_read_u64(buf + Mem.offset_of[abi.HeliosKmdEscapeMapShm, :offset_bytes]())
  req_len = Mem.volatile_read_u64(buf + Mem.offset_of[abi.HeliosKmdEscapeMapShm, :length_bytes]())
  map_flags = Mem.volatile_read_u32(buf + Mem.offset_of[abi.HeliosKmdEscapeMapShm, :map_flags]())
  read_only = (map_flags & 1_u32) != 0_u32
  wow64_sub = (map_flags & 2_u32) != 0_u32

  eff_kstart = if kmd_priv_start <= total_shm then kmd_priv_start else 0_u64 end
  eff_klen = if kmd_priv_len <= total_shm - eff_kstart then kmd_priv_len else 0_u64 end

  # Formally verified bounds + page alignment + KMD-private-page exclusion check!
  if !astate.escape_map_shm_range_valid?(req_off, req_len, total_shm, eff_kstart, eff_klen, wow64_sub)
    Mem.volatile_write_u32(buf + Mem.offset_of[abi.HeliosKmdEscapeHeader, :status](), abi.STATUS_INVALID_PARAMETER.to_u32)
    return abi.STATUS_INVALID_PARAMETER
  end

  mut mapped_va: UInt64 = 0_u64
  mapped_va_addr = trusted(reason: "takes address of stack out-param mapped_va for ZwMapViewOfSection") do
    nt.ptr_to_u64(Mem.addr_of(mapped_va))
  end
  st = nt.map_physical_section_to_current_process(
    bar4_phys + req_off,
    req_len,
    read_only,
    wow64_sub,
    mapped_va_addr
  )
  Mem.volatile_write_u32(buf + Mem.offset_of[abi.HeliosKmdEscapeHeader, :status](), st.to_u32)
  return st if !abi.nt_success?(st)

  Mem.volatile_write_u64(buf + Mem.offset_of[abi.HeliosKmdEscapeMapShm, :mapped_user_va](), mapped_va)
  Mem.volatile_write_u64(buf + Mem.offset_of[abi.HeliosKmdEscapeMapShm, :total_shm_size](), total_shm)
  abi.STATUS_SUCCESS
end

def handle_escape_lease_queue(adp_addr: UInt64, proc_tag: UInt32, buf: UInt64, buf_sz: UInt32, is_release: Bool) -> Int32
  req_sz = Mem.size_of[abi.HeliosKmdEscapeLeaseQueue]().to_u32 # 48 B
  return abi.STATUS_INVALID_PARAMETER if buf_sz < req_sz

  q_cnt = Mem.volatile_read_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :shm_queue_count]())
  eff_qcnt = if q_cnt >= 2_u32 && q_cnt <= 64_u32 then q_cnt else 4_u32 end
  q_arr = adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :queue_owner_proc]()

  if is_release
    qid = Mem.volatile_read_u32(buf + Mem.offset_of[abi.HeliosKmdEscapeLeaseQueue, :queue_id]())
    return abi.STATUS_INVALID_PARAMETER if !astate.umd_queue_id_valid?(qid, eff_qcnt)
    owner = Mem.volatile_read_u32(q_arr + qid.to_u64 * 4_u64)
    if owner == proc_tag || proc_tag == 0_u32
      pay_q = wire.encode_reclaim_queue(qid.to_u64)
      _ = adp.adapter_send_wddm_cmd(adp_addr, wire.OP_CTRL_DESTROY_CONTEXT, 0_u16, wire.RECLAIM_QUEUE_CONTEXT_ID, pay_q, false)
      Mem.volatile_write_u32(q_arr + qid.to_u64 * 4_u64, 0_u32)
      Mem.volatile_write_u32(buf + Mem.offset_of[abi.HeliosKmdEscapeHeader, :status](), 0_u32)
      return abi.STATUS_SUCCESS
    end
    return abi.STATUS_ACCESS_DENIED
  end

  # Lease first free queue in [1..eff_qcnt-1] atomically (Queue 0 is strictly reserved for Q_KMD!)
  owner_tag = if proc_tag != 0_u32 then proc_tag else 1_u32 end
  mut q: UInt32 = 1_u32
  while q < eff_qcnt
    slot_addr = q_arr + q.to_u64 * 4_u64
    if Atomic.cas_i32(slot_addr, 0_i32, owner_tag.to_i32)
      Mem.volatile_write_u32(buf + Mem.offset_of[abi.HeliosKmdEscapeLeaseQueue, :queue_id](), q)
      Mem.volatile_write_u16(buf + Mem.offset_of[abi.HeliosKmdEscapeLeaseQueue, :sync_slot_start](), 0_u16)
      Mem.volatile_write_u16(buf + Mem.offset_of[abi.HeliosKmdEscapeLeaseQueue, :sync_slot_count](), 0_u16)
      Mem.volatile_write_u64(buf + Mem.offset_of[abi.HeliosKmdEscapeLeaseQueue, :session_epoch](),
        Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :shm_session_epoch]()))
      Mem.volatile_write_u32(buf + Mem.offset_of[abi.HeliosKmdEscapeHeader, :status](), 0_u32)
      return abi.STATUS_SUCCESS
    end
    q += 1_u32
  end
  Mem.volatile_write_u32(buf + Mem.offset_of[abi.HeliosKmdEscapeHeader, :status](), abi.STATUS_INSUFFICIENT_RESOURCES.to_u32)
  abi.STATUS_INSUFFICIENT_RESOURCES
end

def handle_escape_sync_slot(adp_addr: UInt64, proc_tag: UInt32, buf: UInt64, buf_sz: UInt32, is_free: Bool) -> Int32
  req_sz = Mem.size_of[abi.HeliosKmdEscapeSyncSlot]().to_u32 # 40 B
  return abi.STATUS_INVALID_PARAMETER if buf_sz < req_sz
  s_arr = adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :sync_slot_owner_proc]()

  if is_free
    slot = Mem.volatile_read_u32(buf + Mem.offset_of[abi.HeliosKmdEscapeSyncSlot, :sync_slot]())
    return abi.STATUS_INVALID_PARAMETER if slot >= 320_u32
    slot_addr = s_arr + slot.to_u64 * 4_u64
    owner = Atomic.load_i32_acquire(slot_addr).to_u32
    if owner == proc_tag || proc_tag == 0_u32
      Atomic.store_i32_release(slot_addr, 0_i32)
      Mem.volatile_write_u32(buf + Mem.offset_of[abi.HeliosKmdEscapeHeader, :status](), 0_u32)
      return abi.STATUS_SUCCESS
    end
    Mem.volatile_write_u32(buf + Mem.offset_of[abi.HeliosKmdEscapeHeader, :status](), abi.STATUS_ACCESS_DENIED.to_u32)
    return abi.STATUS_ACCESS_DENIED
  end

  init_val = Mem.volatile_read_u64(buf + Mem.offset_of[abi.HeliosKmdEscapeSyncSlot, :initial_value]())
  owner_tag = if proc_tag != 0_u32 then proc_tag else 1_u32 end
  mut s: UInt32 = 0_u32
  while s < 320_u32
    slot_addr = s_arr + s.to_u64 * 4_u64
    if Atomic.cas_i32(slot_addr, 0_i32, owner_tag.to_i32)
      # Initialize SHM sync_slots[s] to requested initial_value if BAR4 is mapped
      bar4_va = Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :bar4_va]())
      if bar4_va != 0_u64
        Atomic.store_u64_release(bar4_va + wire.sync_slot_shm_offset(s.to_u16), init_val)
      end
      Mem.volatile_write_u32(buf + Mem.offset_of[abi.HeliosKmdEscapeSyncSlot, :sync_slot](), s)
      Mem.volatile_write_u32(buf + Mem.offset_of[abi.HeliosKmdEscapeSyncSlot, :partition](), 0_u32) # 0 = UMD [0..319]
      Mem.volatile_write_u32(buf + Mem.offset_of[abi.HeliosKmdEscapeHeader, :status](), 0_u32)
      return abi.STATUS_SUCCESS
    end
    s += 1_u32
  end
  Mem.volatile_write_u32(buf + Mem.offset_of[abi.HeliosKmdEscapeHeader, :status](), abi.STATUS_INSUFFICIENT_RESOURCES.to_u32)
  abi.STATUS_INSUFFICIENT_RESOURCES
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_escape(miniport_ctx: RawPtr, arg_ptr: RawPtr) -> Int32
  adp_addr = nt.ptr_to_u64(miniport_ctx)
  arg = nt.ptr_to_u64(arg_ptr)
  return abi.STATUS_INVALID_PARAMETER if adp_addr == 0_u64 || arg == 0_u64

  # Reject non-PASSIVE_LEVEL escapes cleanly
  return abi.STATUS_INVALID_PARAMETER if nt.current_irql != 0_u8

  buf = Mem.volatile_read_u64(arg + Mem.offset_of[abi.DxgkEscapeArg, :p_private_driver_data]())
  buf_sz = Mem.volatile_read_u32(arg + Mem.offset_of[abi.DxgkEscapeArg, :private_driver_data_size]())
  return abi.STATUS_INVALID_PARAMETER if buf == 0_u64 || (buf % 4_u64) != 0_u64 || buf_sz < 24_u32

  magic = Mem.volatile_read_u32(buf + Mem.offset_of[abi.HeliosKmdEscapeHeader, :magic]())
  ver = Mem.volatile_read_u32(buf + Mem.offset_of[abi.HeliosKmdEscapeHeader, :version]())
  opcode = Mem.volatile_read_u32(buf + Mem.offset_of[abi.HeliosKmdEscapeHeader, :opcode]())
  psize = Mem.volatile_read_u32(buf + Mem.offset_of[abi.HeliosKmdEscapeHeader, :payload_size]())
  return abi.STATUS_INVALID_PARAMETER if !astate.escape_header_valid?(magic, ver, psize, buf_sz, 24_u32)

  # Resolve owning process tag: prefer HeliosKmdProcess.proc_tag, fall back to PsGetCurrentProcessId()
  # so both WDDM devices and D3DKMTEscape callers (helios_ogl) get exact PID-scoped reclamation on DestroyProcess!
  mut proc_tag: UInt32 = 0_u32
  h_dev = Mem.volatile_read_u64(arg + Mem.offset_of[abi.DxgkEscapeArg, :h_device]())
  if h_dev != 0_u64
    h_proc = Mem.volatile_read_u64(h_dev + Mem.offset_of[adp.HeliosKmdDevice, :h_kmd_process]())
    if h_proc != 0_u64
      proc_tag = Mem.volatile_read_u32(h_proc + Mem.offset_of[adp.HeliosKmdProcess, :proc_tag]())
    end
  end
  if proc_tag == 0_u32
    proc_tag = nt.current_process_id
  end

  if opcode == abi.ESC_QUERY_SHM_INFO
    req_sz = Mem.size_of[abi.HeliosKmdEscapeQueryShmInfo]().to_u32 # 64 B
    return abi.STATUS_INVALID_PARAMETER if buf_sz < req_sz
    Mem.volatile_write_u64(buf + Mem.offset_of[abi.HeliosKmdEscapeQueryShmInfo, :total_shm_size](),
      Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :shm_total_size]()))
    Mem.volatile_write_u32(buf + Mem.offset_of[abi.HeliosKmdEscapeQueryShmInfo, :queue_count](),
      Mem.volatile_read_u32(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :shm_queue_count]()))
    Mem.volatile_write_u32(buf + Mem.offset_of[abi.HeliosKmdEscapeQueryShmInfo, :kmd_reserved_queues](), 1_u32)
    Mem.volatile_write_u64(buf + Mem.offset_of[abi.HeliosKmdEscapeQueryShmInfo, :coherent_heap_offset](),
      Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :shm_coherent_heap_off]()))
    Mem.volatile_write_u64(buf + Mem.offset_of[abi.HeliosKmdEscapeQueryShmInfo, :coherent_heap_size](),
      Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :shm_coherent_heap_sz]()))
    Mem.volatile_write_u64(buf + Mem.offset_of[abi.HeliosKmdEscapeQueryShmInfo, :host_features](),
      Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :shm_host_features]()))
    Mem.volatile_write_u32(buf + Mem.offset_of[abi.HeliosKmdEscapeHeader, :status](), 0_u32)
    abi.STATUS_SUCCESS
  elsif opcode == abi.ESC_MAP_SHM_USER
    handle_escape_map_shm_user(adp_addr, buf, buf_sz)
  elsif opcode == abi.ESC_UNMAP_SHM_USER
    req_sz = Mem.size_of[abi.HeliosKmdEscapeMapShm]().to_u32
    return abi.STATUS_INVALID_PARAMETER if buf_sz < req_sz
    uva = Mem.volatile_read_u64(buf + Mem.offset_of[abi.HeliosKmdEscapeMapShm, :mapped_user_va]())
    st = nt.unmap_user_section_view(uva)
    Mem.volatile_write_u32(buf + Mem.offset_of[abi.HeliosKmdEscapeHeader, :status](), st.to_u32)
    st
  elsif opcode == abi.ESC_LEASE_SHM_QUEUE
    handle_escape_lease_queue(adp_addr, proc_tag, buf, buf_sz, false)
  elsif opcode == abi.ESC_RELEASE_SHM_QUEUE
    handle_escape_lease_queue(adp_addr, proc_tag, buf, buf_sz, true)
  elsif opcode == abi.ESC_ALLOC_GET_GLOBAL_ID
    req_sz = Mem.size_of[abi.HeliosKmdEscapeAllocGlobalId]().to_u32 # 48 B
    return abi.STATUS_INVALID_PARAMETER if buf_sz < req_sz
    kmt_h = Mem.volatile_read_u32(buf + Mem.offset_of[abi.HeliosKmdEscapeAllocGlobalId, :kmt_alloc_handle]())
    return abi.STATUS_INVALID_PARAMETER if kmt_h == 0_u32
    # Resolve KMD allocation handle via WDDM 2.0 DxgkCbAcquireHandleData (+0x120) / Release (+0x128)
    mut rel_buf: FixedArray[UInt64, 2] = FixedArray.filled(0_u64)
    a_addr = adp.dxgk_cb_acquire_alloc_handle(adp_addr, kmt_h, nt.ptr_to_u64(Mem.addr_of(rel_buf)))
    if a_addr == 0_u64
      adp.dxgk_cb_release_alloc_handle(adp_addr, nt.ptr_to_u64(Mem.addr_of(rel_buf)))
      return abi.STATUS_INVALID_PARAMETER
    end
    umd = a_addr + Mem.offset_of[adp.HeliosKmdAllocation, :umd_data]()
    gid = Mem.volatile_read_u64(a_addr + Mem.offset_of[adp.HeliosKmdAllocation, :global_surf_id]())
    asz = Mem.volatile_read_u64(umd + Mem.offset_of[abi.HeliosUmdPrivateDriverData, :allocation_size]())
    adp.dxgk_cb_release_alloc_handle(adp_addr, nt.ptr_to_u64(Mem.addr_of(rel_buf)))
    Mem.volatile_write_u64(buf + Mem.offset_of[abi.HeliosKmdEscapeAllocGlobalId, :global_surf_id](), gid)
    Mem.volatile_write_u64(buf + Mem.offset_of[abi.HeliosKmdEscapeAllocGlobalId, :allocation_size](), asz)
    Mem.volatile_write_u32(buf + Mem.offset_of[abi.HeliosKmdEscapeHeader, :status](), 0_u32)
    abi.STATUS_SUCCESS
  elsif opcode == abi.ESC_ALLOC_SYNC_SLOT
    handle_escape_sync_slot(adp_addr, proc_tag, buf, buf_sz, false)
  elsif opcode == abi.ESC_FREE_SYNC_SLOT
    handle_escape_sync_slot(adp_addr, proc_tag, buf, buf_sz, true)
  elsif opcode == abi.ESC_QUERY_HOST_TELEMETRY
    req_sz = Mem.size_of[abi.HeliosKmdEscapeTelemetry]().to_u32
    return abi.STATUS_INVALID_PARAMETER if buf_sz < req_sz
    sb = Mem.volatile_read_u64(adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :status_block_va]())
    if sb != 0_u64
      Mem.volatile_write_u64(buf + Mem.offset_of[abi.HeliosKmdEscapeTelemetry, :host_heartbeat_ns](), Atomic.load_u64_acquire(sb + wire.HSB_OFF_HOST_HEARTBEAT_NS))
      Mem.volatile_write_u64(buf + Mem.offset_of[abi.HeliosKmdEscapeTelemetry, :vram_used_bytes](), Atomic.load_u64_acquire(sb + wire.HSB_OFF_VRAM_USED_BYTES))
      Mem.volatile_write_u64(buf + Mem.offset_of[abi.HeliosKmdEscapeTelemetry, :vram_hard_limit_bytes](), Atomic.load_u64_acquire(sb + wire.HSB_OFF_VRAM_HARD_LIMIT_BYTES))
      Mem.volatile_write_u64(buf + Mem.offset_of[abi.HeliosKmdEscapeTelemetry, :kmd_fence_node0](), Atomic.load_u64_acquire(sb + wire.HSB_OFF_KMD_FENCE_COMPLETED))
      Mem.volatile_write_u64(buf + Mem.offset_of[abi.HeliosKmdEscapeTelemetry, :kmd_fence_node1](), Atomic.load_u64_acquire(sb + wire.HSB_OFF_KMD_FENCE_NODE1_COMPLETED))
      Mem.volatile_write_u64(buf + Mem.offset_of[abi.HeliosKmdEscapeTelemetry, :kmd_vsync_seq](), Atomic.load_u64_acquire(sb + wire.HSB_OFF_KMD_VSYNC_SEQ))
      Mem.volatile_write_u32(buf + Mem.offset_of[abi.HeliosKmdEscapeTelemetry, :active_primary_surf_id](), Atomic.load_i32_acquire(sb + wire.HSB_OFF_KMD_ACTIVE_PRIMARY_SURF).to_u32)
      Mem.volatile_write_u32(buf + Mem.offset_of[abi.HeliosKmdEscapeTelemetry, :sticky_device_lost](), Atomic.load_i32_acquire(sb + wire.HSB_OFF_STICKY_DEVICE_LOST).to_u32)
    end
    Mem.volatile_write_u32(buf + Mem.offset_of[abi.HeliosKmdEscapeHeader, :status](), 0_u32)
    abi.STATUS_SUCCESS
  elsif opcode == abi.ESC_SET_DEBUG_MASK
    req_sz = Mem.size_of[abi.HeliosKmdEscapeDebugMask]().to_u32
    return abi.STATUS_INVALID_PARAMETER if buf_sz < req_sz
    dm_addr = adp_addr + Mem.offset_of[adp.HeliosKmdAdapter, :debug_mask]()
    prev = Mem.volatile_read_u32(dm_addr)
    next_m = Mem.volatile_read_u32(buf + Mem.offset_of[abi.HeliosKmdEscapeDebugMask, :debug_mask]())
    Mem.volatile_write_u32(dm_addr, next_m)
    Mem.volatile_write_u32(buf + Mem.offset_of[abi.HeliosKmdEscapeDebugMask, :prev_mask](), prev)
    Mem.volatile_write_u32(buf + Mem.offset_of[abi.HeliosKmdEscapeHeader, :status](), 0_u32)
    abi.STATUS_SUCCESS
  else
    abi.STATUS_INVALID_PARAMETER
  end
end

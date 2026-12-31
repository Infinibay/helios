# Helios D3D12 UMD — Live helios-client-core KMD Escape & SHM Transport Bridge (`no_alloc`)
# Owns:    HeapAlloc-backed Umd12ShmSession attaching via WDDM pfnEscapeCb (ESC_QUERY_SHM_INFO ->
#          ESC_LEASE_SHM_QUEUE -> ESC_MAP_SHM_USER -> ESC_ALLOC_SYNC_SLOT), live SPSC CmdRing/BulkArena
#          OP_VK_QUEUE_SUBMIT2, OP_VK_IMPORT/SYNC_SHARED_SURFACE (0x0161/0x0162), O(1) SHM sync_slot
#          monitored fence reads, and 48B HeliosDmaPrivateData dual-queue sync tokens (NEVER OP_WSI_PRESENT!).
# Safety:  100% pure no_alloc Demantoid; zero static mut aggregates (immune to #641).

module HeliosUmd12ShmBridge
no_alloc

import helios_client_core.win_heap as wheap
import helios_client_core.wddm_abi as wabi
import helios_client_core.win_shm_transport as tr
import helios_client_core.vk_wire_client as vkw

pub const OP_CTRL_CREATE_CONTEXT: UInt16 = 0x0004_u16
pub const OP_CTRL_DESTROY_CONTEXT: UInt16 = 0x0005_u16
pub const UMD12_HCMD_SCRATCH_BYTES: UInt64 = 4096_u64
# WDK D3DDDI_DEVICECALLBACKS slot index for pfnEscapeCb (slot 9 in d3dumddi.h)
pub const D3DDDI_KT_SLOT_ESCAPE_CB: Int64 = 9

pub struct Umd12ShmSession
  attached: Bool
  pfn_escape_cb: RawPtr
  h_rt_adapter: RawPtr
  h_rt_device: RawPtr
  transport: tr.WinShmTransport
  hcmd_buf_ptr: RawPtr
  hcmd_recorder: vkw.HcmdRecorder
  sync_slot: UInt32
  active_ctx_id: UInt32
  submitted_batches: UInt64
end

def load_umd12_session(sess_ptr: RawPtr) -> Umd12ShmSession
  mut out = Umd12ShmSession.new(
    attached: false,
    pfn_escape_cb: Ffi.null,
    h_rt_adapter: Ffi.null,
    h_rt_device: Ffi.null,
    transport: tr.WinShmTransport.new(
      shm_base: 0_u64, shm_len: 0_u64, queue_id: 0_u32, max_inline: 0_u32,
      status_off: 0_u64, qt_off: 0_u64, cmd_off: 0_u64, cmd_cap: 0_u64,
      comp_off: 0_u64, comp_cap: 0_u64, ba_off: 0_u64, ba_sz: 0_u64,
      g2h_off: 0_u64, g2h_cap: 0_u64, h2g_off: 0_u64, h2g_cap: 0_u64,
      coh_heap_off: 0_u64, coh_heap_sz: 0_u64, slab_size: 0_u64, slab_count: 0_u32,
      active_features: 0_u64, context_id: 0_u32, next_seq_id: 1_u64,
      host_sem_id: 0_u64, next_timeline_val: 1_u64, last_submitted_val: 0_u64,
      kmd_sync_slot: wabi.DMA_SYNC_SLOT_NONE
    ),
    hcmd_buf_ptr: Ffi.null,
    hcmd_recorder: trusted(reason: "create placeholder HcmdRecorder before overwrite") do
      vkw.HcmdRecorder.create(Ffi.null, 0_u64, false)
    end,
    sync_slot: wabi.DMA_SYNC_SLOT_NONE,
    active_ctx_id: 0_u32,
    submitted_batches: 0_u64
  )
  trusted(reason: "copy Umd12ShmSession from HeapAlloc block") do
    wheap.fs_copy_bytes!(Mem.addr_of(out), sess_ptr, Mem.size_of[Umd12ShmSession]())
  end
  out
end

def store_umd12_session!(sess_ptr: RawPtr, sess: Umd12ShmSession)
  s = sess
  trusted(reason: "write back Umd12ShmSession into HeapAlloc block") do
    wheap.fs_copy_bytes!(sess_ptr, Mem.addr_of(s), Mem.size_of[Umd12ShmSession]())
  end
end

# Attaches a D3D12 device directly to KMD BAR4 SHM via helios-client-core's WinShmTransport.attach_via_escape!.
pub trusted def attach_umd12_shm_session!(
  pfn_escape_cb: RawPtr,
  h_rt_adapter: RawPtr,
  h_rt_device: RawPtr
) -> RawPtr
  return Ffi.null if Ffi.null?(pfn_escape_cb)
  wow64_cap = if Mem.size_of[RawPtr]() == 4_u64 then tr.WOW64_MAX_VIEW_BYTES else 0_u64 end
  mut transport = match tr.WinShmTransport.attach_via_escape!(pfn_escape_cb, h_rt_adapter, h_rt_device, Ffi.null, wow64_cap)
    when Some(t) then t
    when None    then return Ffi.null
  end

  mut sreq = wabi.HeliosKmdEscapeSyncSlot.create_alloc(0_u64)
  rc_s = tr.escape_alloc_sync_slot!(pfn_escape_cb, h_rt_adapter, h_rt_device, Ffi.null, 0_u64, mut sreq)
  sync_slot = if rc_s >= 0_i32 then sreq.sync_slot else wabi.DMA_SYNC_SLOT_NONE end

  ctx_id: UInt32 = transport.queue_id + 1_u32
  transport.set_context_id!(ctx_id)
  transport.set_timeline_sem!(0x9200_u64 + ctx_id.to_u64, sync_slot)

  # Register D3D12 context with helios-host over live SPSC SHM CmdRing
  mut ctx_payload: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
  trusted(reason: "encode OP_CTRL_CREATE_CONTEXT payload for D3D12 UMD") do
    Mem.volatile_write_u32(Mem.addr_of(ctx_payload), ctx_id)
    Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(ctx_payload), 4), 3_u32) # D3D12 client kind
  end
  _ = transport.send_async!(OP_CTRL_CREATE_CONTEXT, ctx_id.to_u64, Mem.addr_of(ctx_payload), 16_u64)

  hcmd_buf = wheap.win_heap_alloc_zeroed(UMD12_HCMD_SCRATCH_BYTES, 16_u64)
  if Ffi.null?(hcmd_buf)
    transport.detach_via_escape!(pfn_escape_cb, h_rt_adapter, h_rt_device, Ffi.null)
    return Ffi.null
  end
  mut rec = vkw.HcmdRecorder.create(hcmd_buf, UMD12_HCMD_SCRATCH_BYTES, false)
  _ = rec.begin!

  sess_sz = Mem.size_of[Umd12ShmSession]()
  sess_ptr = wheap.win_heap_alloc_zeroed(sess_sz, 8_u64)
  if Ffi.null?(sess_ptr)
    wheap.win_heap_free(hcmd_buf, UMD12_HCMD_SCRATCH_BYTES, 16_u64)
    transport.detach_via_escape!(pfn_escape_cb, h_rt_adapter, h_rt_device, Ffi.null)
    return Ffi.null
  end
  mut sess = Umd12ShmSession.new(
    attached: true,
    pfn_escape_cb: pfn_escape_cb,
    h_rt_adapter: h_rt_adapter,
    h_rt_device: h_rt_device,
    transport: transport,
    hcmd_buf_ptr: hcmd_buf,
    hcmd_recorder: rec,
    sync_slot: sync_slot,
    active_ctx_id: ctx_id,
    submitted_batches: 0_u64
  )
  store_umd12_session!(sess_ptr, sess)
  sess_ptr
end

# Submits recorded HCMD stream to helios-host via OP_VK_QUEUE_SUBMIT2 and returns 48B HeliosDmaPrivateData token.
pub trusted def umd12_submit_batch!(
  sess_ptr: RawPtr,
  opcode: UInt32,
  flags: UInt32,
  global_surf_id: UInt64
) -> wabi.HeliosDmaPrivateData
  if Ffi.null?(sess_ptr)
    return wabi.HeliosDmaPrivateData.create(opcode, flags, 0_u64, 0_u64, global_surf_id, wabi.DMA_SYNC_SLOT_NONE, 0_u32)
  end
  mut s = load_umd12_session(sess_ptr)
  if !s.attached
    return wabi.HeliosDmaPrivateData.create(opcode, flags, 0_u64, 0_u64, global_surf_id, wabi.DMA_SYNC_SLOT_NONE, 0_u32)
  end
  _ = s.hcmd_recorder.finish!
  stream_len = s.hcmd_recorder.byte_len
  milestone = s.transport.next_timeline_milestone!
  _ = s.transport.send_async!(vkw.OP_VK_QUEUE_SUBMIT2, s.active_ctx_id.to_u64, s.hcmd_buf_ptr, stream_len)
  if global_surf_id != 0_u64
    mut sync_req = vkw.encode_sync_shared_surface_req(global_surf_id, s.transport.host_sem_id, milestone)
    _ = s.transport.send_async!(vkw.OP_VK_SYNC_SHARED_SURFACE, s.active_ctx_id.to_u64, Mem.addr_of(sync_req), 24_u64)
  end
  s.hcmd_recorder.reset!
  _ = s.hcmd_recorder.begin!
  s.submitted_batches += 1_u64
  tok = s.transport.build_dma_sync_token(opcode, flags, global_surf_id, s.sync_slot)
  store_umd12_session!(sess_ptr, s)
  tok
end

# Sends OP_VK_IMPORT_SHARED_SURFACE (0x0161) to helios-host when opening a cross-process NT handle resource.
pub trusted def umd12_import_shared_surface!(sess_ptr: RawPtr, guest_img_h: UInt64, global_surf_id: UInt64) -> Int32
  return tr.SHM_TR_OK if Ffi.null?(sess_ptr) || global_surf_id == 0_u64
  mut s = load_umd12_session(sess_ptr)
  return tr.SHM_TR_OK if !s.attached
  mut req = vkw.encode_import_shared_surface_req(guest_img_h, global_surf_id)
  rc = s.transport.send_async!(vkw.OP_VK_IMPORT_SHARED_SURFACE, s.active_ctx_id.to_u64, Mem.addr_of(req), 16_u64)
  store_umd12_session!(sess_ptr, s)
  rc
end

# O(1) lock-free read of host-completed monitored fence value from BAR4 HostStatusBlock sync_slot / CL3.
pub trusted def umd12_read_completed_fence(sess_ptr: RawPtr, fallback_val: UInt64) -> UInt64
  return fallback_val if Ffi.null?(sess_ptr)
  s = load_umd12_session(sess_ptr)
  return fallback_val if !s.attached
  if s.sync_slot != wabi.DMA_SYNC_SLOT_NONE && s.sync_slot < 480_u32
    v = s.transport.read_sync_slot(s.sync_slot.to_u16)
    if v > fallback_val then v else fallback_val end
  else
    k = s.transport.read_kmd_fence_completed
    if k > fallback_val then k else fallback_val end
  end
end

# Cleanly detaches Umd12ShmSession on DestroyDevice.
pub trusted def detach_umd12_shm_session!(sess_ptr: RawPtr)
  return if Ffi.null?(sess_ptr)
  mut s = load_umd12_session(sess_ptr)
  if s.attached
    mut bye: FixedArray[UInt8, 8] = FixedArray.filled(0_u8)
    trusted(reason: "encode OP_CTRL_DESTROY_CONTEXT payload") do
      Mem.volatile_write_u32(Mem.addr_of(bye), s.active_ctx_id)
    end
    _ = s.transport.send_async!(OP_CTRL_DESTROY_CONTEXT, s.active_ctx_id.to_u64, Mem.addr_of(bye), 8_u64)
    if s.sync_slot != wabi.DMA_SYNC_SLOT_NONE
      _ = tr.escape_free_sync_slot!(s.pfn_escape_cb, s.h_rt_adapter, s.h_rt_device, Ffi.null, s.sync_slot)
    end
    s.transport.detach_via_escape!(s.pfn_escape_cb, s.h_rt_adapter, s.h_rt_device, Ffi.null)
  end
  if !Ffi.null?(s.hcmd_buf_ptr)
    wheap.win_heap_free(s.hcmd_buf_ptr, UMD12_HCMD_SCRATCH_BYTES, 16_u64)
  end
  wheap.win_heap_free(sess_ptr, Mem.size_of[Umd12ShmSession](), 8_u64)
end

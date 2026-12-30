# Helios OpenGL 4.6 WGL ICD — Live helios-client-core KMD Escape & SHM Transport Bridge (`no_alloc`)
# Owns:    Win32 D3DKMT (gdi32.dll) Escape/Present thunks + HeapAlloc-backed OglShmSession
#          binding WinShmTransport (ESC_QUERY_SHM_INFO -> ESC_LEASE_SHM_QUEUE -> ESC_MAP_SHM_USER
#          -> ESC_ALLOC_SYNC_SLOT), live SPSC CmdRing/BulkArena HCMD submission (OP_VK_QUEUE_SUBMIT2),
#          SharedResourceTable sync (0x0160..0x0162), and WDDM D3DKMTPresent (NEVER OP_WSI_PRESENT!).
# Safety:  100% pure no_alloc Demantoid; zero static mut aggregates (immune to #641).

module HeliosOglShmBridge
no_alloc

import helios_client_core.win_heap as wheap
import helios_client_core.wddm_abi as wabi
import helios_client_core.win_shm_transport as tr
import helios_client_core.vk_wire_client as vkw

# ============================================================================
# 1. WDK D3DKMT Structs (Fixed-Width / Pointer-Width Exact on x64 & x86)
# ============================================================================

pub const OP_CTRL_CREATE_CONTEXT: UInt16 = 0x0004_u16
pub const OP_CTRL_DESTROY_CONTEXT: UInt16 = 0x0005_u16
pub const D3DKMT_ESCAPE_DRIVERPRIVATE: UInt32 = 0_u32
pub const OGL_HCMD_SCRATCH_BYTES: UInt64 = 4096_u64

#[repr(C)]
pub struct D3dKmtOpenAdapterFromHdc
  hdc: RawPtr
  h_adapter: UInt32
  luid_low: UInt32
  luid_high: Int32
  vidpn_source_id: UInt32
end

#[repr(C)]
pub struct D3dKmtCloseAdapter
  h_adapter: UInt32
end

# Matches WDK D3DKMT_ESCAPE (x64: 32B; x86: 28B)
#[repr(C)]
pub struct D3dKmtEscape
  h_adapter: UInt32
  h_device: UInt32
  esc_type: UInt32
  flags: UInt32
  p_private_driver_data: RawPtr
  private_driver_data_size: UInt32
  h_context: UInt32
end

# Live HeapAlloc-backed OpenGL SHM + KMT session (stored via scalar RawPtr; zero static mut aggregates)
pub struct OglShmSession
  kmt_adapter: UInt32
  kmt_device: UInt32
  attached: Bool
  pfn_open_adapter_hdc: RawPtr
  pfn_close_adapter: RawPtr
  pfn_kmt_escape: RawPtr
  pfn_kmt_present: RawPtr
  transport: tr.WinShmTransport
  hcmd_buf_ptr: RawPtr
  hcmd_recorder: vkw.HcmdRecorder
  sync_slot: UInt32
  active_ctx_id: UInt32
  submitted_batches: UInt64
end

# ============================================================================
# 2. D3DKMTEscape Invoker & Live KMD SHM Attach / Detach
# ============================================================================

# Invokes gdi32!D3DKMTEscape(&D3DKMT_ESCAPE) via __stdcall/Win64 system ABI.
pub trusted def kmt_escape_raw!(
  pfn_kmt_escape: RawPtr,
  h_adapter: UInt32,
  h_device: UInt32,
  data_ptr: RawPtr,
  data_size: UInt32
) -> Int32
  return tr.SHM_TR_ERR_INVALID if Ffi.null?(pfn_kmt_escape) || Ffi.null?(data_ptr) || data_size < 24_u32
  mut esc = D3dKmtEscape.new(
    h_adapter: h_adapter,
    h_device: h_device,
    esc_type: D3DKMT_ESCAPE_DRIVERPRIVATE,
    flags: 0_u32,
    p_private_driver_data: data_ptr,
    private_driver_data_size: data_size,
    h_context: 0_u32
  )
  trusted(reason: "invoke gdi32!D3DKMTEscape with system calling convention") do
    Ffi.call_system[Int32](pfn_kmt_escape, Mem.addr_of(esc))
  end
end

# Allocates & attaches an OglShmSession via D3DKMTOpenAdapterFromHdc + D3DKMTEscape (ESC_QUERY_SHM_INFO,
# ESC_LEASE_SHM_QUEUE, ESC_MAP_SHM_USER, ESC_ALLOC_SYNC_SLOT) + OP_CTRL_CREATE_CONTEXT on CmdRing.
pub trusted def attach_ogl_shm_session!(
  hdc: RawPtr,
  pfn_open_adapter_hdc: RawPtr,
  pfn_close_adapter: RawPtr,
  pfn_kmt_escape: RawPtr,
  pfn_kmt_present: RawPtr
) -> RawPtr
  return Ffi.null if Ffi.null?(pfn_kmt_escape)
  mut h_adapter: UInt32 = 0_u32
  if !Ffi.null?(pfn_open_adapter_hdc) && !Ffi.null?(hdc)
    mut oa = D3dKmtOpenAdapterFromHdc.new(
      hdc: hdc, h_adapter: 0_u32, luid_low: 0_u32, luid_high: 0_i32, vidpn_source_id: 0_u32
    )
    rc_oa = trusted(reason: "invoke gdi32!D3DKMTOpenAdapterFromHdc") do
      Ffi.call_system[Int32](pfn_open_adapter_hdc, Mem.addr_of(oa))
    end
    return Ffi.null if rc_oa < 0_i32
    h_adapter = oa.h_adapter
  end

  # 1. ESC_QUERY_SHM_INFO
  mut info = wabi.HeliosKmdEscapeQueryShmInfo.create
  rc_q = kmt_escape_raw!(pfn_kmt_escape, h_adapter, 0_u32, Mem.addr_of(info), wabi.WDDM_ABI_ESC_QUERY_SHM_SIZE.to_u32)
  if rc_q < 0_i32 || info.header.status < 0_i32 || info.total_shm_size < tr.SHM_PAGE_SIZE * 4_u64
    return Ffi.null
  end

  # 2. ESC_LEASE_SHM_QUEUE
  mut lease = wabi.HeliosKmdEscapeLeaseQueue.create_lease(tr.SHM_QUEUE_ROLE_GENERAL)
  rc_l = kmt_escape_raw!(pfn_kmt_escape, h_adapter, 0_u32, Mem.addr_of(lease), wabi.WDDM_ABI_ESC_LEASE_QUEUE_SIZE.to_u32)
  return Ffi.null if rc_l < 0_i32 || lease.header.status < 0_i32

  # 3. ESC_MAP_SHM_USER (WoW64 32-bit clamps to 64 MiB sub-range so VA space never exhausts)
  is_wow64 = Mem.size_of[RawPtr]() == 4_u64
  map_len = if is_wow64
    tr.wow64_clamped_view_len(info.total_shm_size, tr.WOW64_MAX_VIEW_BYTES)
  else
    info.total_shm_size - (info.total_shm_size % tr.SHM_PAGE_SIZE)
  end
  map_flags = if map_len < info.total_shm_size then wabi.MAP_SHM_FLAG_WOW64_SUBRANGE else 0_u32 end
  mut map_req = wabi.HeliosKmdEscapeMapShm.create_map(0_u64, map_len, map_flags)
  rc_m = kmt_escape_raw!(pfn_kmt_escape, h_adapter, 0_u32, Mem.addr_of(map_req), wabi.WDDM_ABI_ESC_MAP_SHM_SIZE.to_u32)
  if rc_m < 0_i32 || map_req.header.status < 0_i32
    mut rel = wabi.HeliosKmdEscapeLeaseQueue.create_release(lease.queue_id)
    _ = kmt_escape_raw!(pfn_kmt_escape, h_adapter, 0_u32, Mem.addr_of(rel), wabi.WDDM_ABI_ESC_LEASE_QUEUE_SIZE.to_u32)
    return Ffi.null
  end

  mut transport = match tr.WinShmTransport.from_mapped_shm(map_req.mapped_user_va, map_len, lease.queue_id)
    when Some(t) then t
    when None
      mut unm = wabi.HeliosKmdEscapeMapShm.create_unmap(map_req.mapped_user_va)
      _ = kmt_escape_raw!(pfn_kmt_escape, h_adapter, 0_u32, Mem.addr_of(unm), wabi.WDDM_ABI_ESC_MAP_SHM_SIZE.to_u32)
      mut rel2 = wabi.HeliosKmdEscapeLeaseQueue.create_release(lease.queue_id)
      _ = kmt_escape_raw!(pfn_kmt_escape, h_adapter, 0_u32, Mem.addr_of(rel2), wabi.WDDM_ABI_ESC_LEASE_QUEUE_SIZE.to_u32)
      return Ffi.null
  end

  # 4. ESC_ALLOC_SYNC_SLOT (KMD monitored sync slot)
  mut sreq = wabi.HeliosKmdEscapeSyncSlot.create_alloc(0_u64)
  rc_s = kmt_escape_raw!(pfn_kmt_escape, h_adapter, 0_u32, Mem.addr_of(sreq), wabi.WDDM_ABI_ESC_SYNC_SLOT_SIZE.to_u32)
  sync_slot = if rc_s >= 0_i32 && sreq.header.status >= 0_i32 then sreq.sync_slot else wabi.DMA_SYNC_SLOT_NONE end

  ctx_id: UInt32 = lease.queue_id + 1_u32
  transport.set_context_id!(ctx_id)
  transport.set_timeline_sem!(0x9100_u64 + ctx_id.to_u64, sync_slot)

  # 5. Emit OP_CTRL_CREATE_CONTEXT (0x0004) onto live SPSC SHM CmdRing
  mut ctx_payload: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
  trusted(reason: "write OP_CTRL_CREATE_CONTEXT payload") do
    Mem.volatile_write_u32(Mem.addr_of(ctx_payload), ctx_id)
    Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(ctx_payload), 4), 2_u32) # OpenGL client kind
  end
  _ = transport.send_async!(OP_CTRL_CREATE_CONTEXT, ctx_id.to_u64, Mem.addr_of(ctx_payload), 16_u64)

  # 6. HeapAlloc HCMD scratch buffer & OglShmSession
  hcmd_buf = wheap.win_heap_alloc_zeroed(OGL_HCMD_SCRATCH_BYTES, 16_u64)
  return Ffi.null if Ffi.null?(hcmd_buf)
  mut rec = vkw.HcmdRecorder.create(hcmd_buf, OGL_HCMD_SCRATCH_BYTES, false)
  _ = rec.begin!

  sess_sz = Mem.size_of[OglShmSession]()
  sess_ptr = wheap.win_heap_alloc_zeroed(sess_sz, 8_u64)
  if Ffi.null?(sess_ptr)
    wheap.win_heap_free(hcmd_buf, OGL_HCMD_SCRATCH_BYTES, 16_u64)
    return Ffi.null
  end
  mut sess = OglShmSession.new(
    kmt_adapter: h_adapter,
    kmt_device: 0_u32,
    attached: true,
    pfn_open_adapter_hdc: pfn_open_adapter_hdc,
    pfn_close_adapter: pfn_close_adapter,
    pfn_kmt_escape: pfn_kmt_escape,
    pfn_kmt_present: pfn_kmt_present,
    transport: transport,
    hcmd_buf_ptr: hcmd_buf,
    hcmd_recorder: rec,
    sync_slot: sync_slot,
    active_ctx_id: ctx_id,
    submitted_batches: 0_u64
  )
  trusted(reason: "copy initialized OglShmSession into HeapAlloc block") do
    wheap.fs_copy_bytes!(sess_ptr, Mem.addr_of(sess), sess_sz)
  end
  sess_ptr
end

# Helper to load/save OglShmSession cleanly via HeapAlloc pointer (zero static mut aggregates).
def load_session(sess_ptr: RawPtr) -> OglShmSession
  mut out = OglShmSession.new(
    kmt_adapter: 0_u32, kmt_device: 0_u32, attached: false,
    pfn_open_adapter_hdc: Ffi.null, pfn_close_adapter: Ffi.null,
    pfn_kmt_escape: Ffi.null, pfn_kmt_present: Ffi.null,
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
    hcmd_recorder: trusted(reason: "create empty placeholder HcmdRecorder before overwrite") do
      vkw.HcmdRecorder.create(Ffi.null, 0_u64, false)
    end,
    sync_slot: wabi.DMA_SYNC_SLOT_NONE, active_ctx_id: 0_u32, submitted_batches: 0_u64
  )
  trusted(reason: "copy OglShmSession from HeapAlloc block") do
    wheap.fs_copy_bytes!(Mem.addr_of(out), sess_ptr, Mem.size_of[OglShmSession]())
  end
  out
end

def store_session!(sess_ptr: RawPtr, sess: OglShmSession)
  s = sess
  trusted(reason: "write back OglShmSession to HeapAlloc block") do
    wheap.fs_copy_bytes!(sess_ptr, Mem.addr_of(s), Mem.size_of[OglShmSession]())
  end
end

# Records a draw into the session's HcmdRecorder.
pub trusted def session_record_draw!(sess_ptr: RawPtr, vtx_count: UInt32, inst_count: UInt32, first_vtx: UInt32) -> Bool
  return false if Ffi.null?(sess_ptr)
  mut s = load_session(sess_ptr)
  return false if !s.attached
  ok = s.hcmd_recorder.cmd_draw!(vtx_count, inst_count, first_vtx, 0_u32)
  store_session!(sess_ptr, s)
  ok
end

# Flushes recorded HCMD stream onto the live SHM CmdRing via OP_VK_QUEUE_SUBMIT2 (0x0200),
# emits OP_VK_SYNC_SHARED_SURFACE (0x0162) when global_surf_id != 0, and returns the 48B WDDM sync token.
pub trusted def session_flush_and_build_present_token!(
  sess_ptr: RawPtr,
  global_surf_id: UInt64,
  swap_interval: Int32
) -> wabi.HeliosDmaPrivateData
  if Ffi.null?(sess_ptr)
    return wabi.HeliosDmaPrivateData.create(
      wabi.DMA_OP_PRESENT_PRIMARY, wabi.DMA_FLAG_VSYNC, 0_u64, 0_u64, global_surf_id, wabi.DMA_SYNC_SLOT_NONE, 0_u32
    )
  end
  mut s = load_session(sess_ptr)
  if !s.attached
    return wabi.HeliosDmaPrivateData.create(
      wabi.DMA_OP_PRESENT_PRIMARY, wabi.DMA_FLAG_VSYNC, 0_u64, 0_u64, global_surf_id, wabi.DMA_SYNC_SLOT_NONE, 0_u32
    )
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
  dma_flags: UInt32 = wabi.DMA_FLAG_WAIT_SEM | wabi.DMA_FLAG_SIGNAL_SLOT |
    if swap_interval == 0_i32 then wabi.DMA_FLAG_FLIP_IMMEDIATE else wabi.DMA_FLAG_VSYNC end
  tok = s.transport.build_dma_sync_token(wabi.DMA_OP_PRESENT_PRIMARY, dma_flags, global_surf_id, s.sync_slot)
  store_session!(sess_ptr, s)
  tok
end

# Cleanly tears down OglShmSession: OP_CTRL_DESTROY_CONTEXT + ESC_FREE_SYNC_SLOT + ESC_UNMAP_SHM_USER + ESC_RELEASE_SHM_QUEUE.
pub trusted def detach_ogl_shm_session!(sess_ptr: RawPtr)
  return if Ffi.null?(sess_ptr)
  mut s = load_session(sess_ptr)
  if s.attached
    mut bye: FixedArray[UInt8, 8] = FixedArray.filled(0_u8)
    trusted(reason: "encode OP_CTRL_DESTROY_CONTEXT payload") do
      Mem.volatile_write_u32(Mem.addr_of(bye), s.active_ctx_id)
    end
    _ = s.transport.send_async!(OP_CTRL_DESTROY_CONTEXT, s.active_ctx_id.to_u64, Mem.addr_of(bye), 8_u64)
    if s.sync_slot != wabi.DMA_SYNC_SLOT_NONE
      mut fslot = wabi.HeliosKmdEscapeSyncSlot.create_free(s.sync_slot)
      _ = kmt_escape_raw!(s.pfn_kmt_escape, s.kmt_adapter, 0_u32, Mem.addr_of(fslot), wabi.WDDM_ABI_ESC_SYNC_SLOT_SIZE.to_u32)
    end
    mut unm = wabi.HeliosKmdEscapeMapShm.create_unmap(s.transport.shm_base)
    _ = kmt_escape_raw!(s.pfn_kmt_escape, s.kmt_adapter, 0_u32, Mem.addr_of(unm), wabi.WDDM_ABI_ESC_MAP_SHM_SIZE.to_u32)
    mut rel = wabi.HeliosKmdEscapeLeaseQueue.create_release(s.transport.queue_id)
    _ = kmt_escape_raw!(s.pfn_kmt_escape, s.kmt_adapter, 0_u32, Mem.addr_of(rel), wabi.WDDM_ABI_ESC_LEASE_QUEUE_SIZE.to_u32)
    if !Ffi.null?(s.pfn_close_adapter) && s.kmt_adapter != 0_u32
      mut ca = D3dKmtCloseAdapter.new(h_adapter: s.kmt_adapter)
      _ = trusted(reason: "invoke gdi32!D3DKMTCloseAdapter") do
        Ffi.call_system[Int32](s.pfn_close_adapter, Mem.addr_of(ca))
      end
    end
  end
  if !Ffi.null?(s.hcmd_buf_ptr)
    wheap.win_heap_free(s.hcmd_buf_ptr, OGL_HCMD_SCRATCH_BYTES, 16_u64)
  end
  wheap.win_heap_free(sess_ptr, Mem.size_of[OglShmSession](), 8_u64)
end

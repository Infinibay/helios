# Helios D3D12 UMD — Live RTX A5000 Vulkan 1.3 SHM Bridge (`no_alloc`)
# Owns:    HeapAlloc-backed Umd12ShmSession attaching via WDDM pfnEscapeCb -> WinShmTransport ->
#          VkGpuClient (`OP_CTRL_CREATE_CONTEXT` -> `OP_VK_CREATE_DEVICE` `dxvk_proto_mode`),
#          real host VkImage/VkImageView/VkBuffer/VkDeviceMemory/VkShaderModule/VkPipeline/VkFence
#          lifecycle, HCMD dynamic rendering + clear + transfer + OP_VK_READ/WRITE_MEMORY_RANGE,
#          O(1) SHM sync_slot monitored fence reads, and 48B HeliosDmaPrivateData tokens.
# Safety:  100% pure no_alloc Demantoid; ZERO CPU pixel buffers or software clear/copy shortcuts;
#          NEVER emits OP_WSI_PRESENT (0x0804); zero static mut aggregates (immune to #641).

module HeliosUmd12ShmBridge
no_alloc

import helios_client_core.win_heap as wheap
import helios_client_core.wddm_abi as wabi
import helios_client_core.win_shm_transport as tr
import helios_client_core.vk_wire_client as vkw
import helios_client_core.vk_gpu_wire as vgw
import helios_client_core.vk_gpu_client as vgc

pub const OP_CTRL_CREATE_CONTEXT: UInt16 = vgw.OP_CTRL_CREATE_CONTEXT
pub const OP_CTRL_DESTROY_CONTEXT: UInt16 = vgw.OP_CTRL_DESTROY_CONTEXT
pub const UMD12_HCMD_SCRATCH_BYTES: UInt64 = 16384_u64
pub const UMD12_FENCE_TIMEOUT_NS: UInt64 = 5_000_000_000_u64
# WDK D3DDDI_DEVICECALLBACKS slot index for pfnEscapeCb (slot 9 in d3dumddi.h)
pub const D3DDDI_KT_SLOT_ESCAPE_CB: Int64 = 9

const STAGE_TOP_OF_PIPE: UInt64 = 0x0000_0001_u64
const STAGE_COLOR_ATT_OUT: UInt64 = 0x0000_0400_u64
const STAGE_TRANSFER: UInt64 = 0x0000_1000_u64
const STAGE_HOST: UInt64 = 0x0000_4000_u64
const ACCESS_COLOR_ATT_RW: UInt64 = 0x0000_0180_u64
const ACCESS_TRANSFER_READ: UInt64 = 0x0000_0800_u64
const ACCESS_TRANSFER_WRITE: UInt64 = 0x0000_1000_u64
const ACCESS_HOST_READ: UInt64 = 0x0000_2000_u64

pub struct Umd12ShmSession
  attached: Bool
  pfn_escape_cb: RawPtr
  h_rt_adapter: RawPtr
  h_rt_device: RawPtr
  rpc_lock_ptr: RawPtr
  vk: vgc.VkGpuClient
  hcmd_buf_ptr: RawPtr
  hcmd_rec: vkw.HcmdRecorder
  sync_slot: UInt32
  fence_h: UInt64
  fence_epoch: UInt64
  empty_layout_h: UInt64
  has_pending_cmds: Bool
  submitted_batches: UInt64
end

pub def f32_to_bits(v: Float32) -> UInt32
  fv = v
  trusted(reason: "read IEEE 754 binary32 bits from stack Float32") do
    Mem.volatile_read_u32(Mem.addr_of(fv))
  end
end

pub def bits_to_f32(b: UInt32) -> Float32
  u = b
  trusted(reason: "reinterpret IEEE 754 binary32 bits as Float32") do
    mut out: Float32 = 0.0_f32
    Mem.volatile_write_u32(Mem.addr_of(out), Mem.volatile_read_u32(Mem.addr_of(u)))
    out
  end
end

def load_session(sess_ptr: RawPtr) -> Umd12ShmSession
  mut out = Umd12ShmSession.new(
    attached: false, pfn_escape_cb: Ffi.null, h_rt_adapter: Ffi.null, h_rt_device: Ffi.null,
    rpc_lock_ptr: Ffi.null, vk: vgc.VkGpuClient.create(tr.WinShmTransport.empty, 1_u8), hcmd_buf_ptr: Ffi.null,
    hcmd_rec: trusted(reason: "init placeholder HcmdRecorder before overwrite") do
      vkw.HcmdRecorder.create(Ffi.null, 0_u64, false)
    end,
    sync_slot: wabi.DMA_SYNC_SLOT_NONE, fence_h: 0_u64, fence_epoch: 0_u64,
    empty_layout_h: 0_u64, has_pending_cmds: false, submitted_batches: 0_u64
  )
  trusted(reason: "load Umd12ShmSession from HeapAlloc block") do
    wheap.fs_copy_bytes!(Mem.addr_of(out), sess_ptr, Mem.size_of[Umd12ShmSession]())
  end
  out
end

def store_session!(sess_ptr: RawPtr, sess: Umd12ShmSession)
  s = sess
  trusted(reason: "store Umd12ShmSession into HeapAlloc block") do
    wheap.fs_copy_bytes!(sess_ptr, Mem.addr_of(s), Mem.size_of[Umd12ShmSession]())
  end
end

trusted def submit_and_wait_session!(mut s: Umd12ShmSession) -> Bool
  return true if !s.has_pending_cmds
  _ = s.hcmd_rec.finish!
  s.fence_epoch += 1_u64
  rc = s.vk.queue_submit2!(0_u32, 0_u32, s.fence_h, s.fence_epoch, s.hcmd_buf_ptr, s.hcmd_rec.byte_len)
  s.hcmd_rec.reset!
  _ = s.hcmd_rec.begin!
  s.has_pending_cmds = false
  s.submitted_batches += 1_u64
  return false if rc != vgw.VK_SUCCESS
  rc_w = s.vk.wait_for_fence!(s.fence_h, UMD12_FENCE_TIMEOUT_NS)
  _ = s.vk.reset_fence!(s.fence_h)
  rc_w == vgw.VK_SUCCESS
end

# Attaches a D3D12 device to KMD BAR4 SHM and initializes real host Vulkan 1.3 VkGpuClient (`dxvk_proto_mode`).
pub trusted def attach_umd12_shm_session!(
  pfn_escape_cb: RawPtr, h_rt_adapter: RawPtr, h_rt_device: RawPtr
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
  transport.set_timeline_sem!(0x9200_u64 + transport.queue_id.to_u64, sync_slot)

  hcmd_buf = wheap.win_heap_alloc_zeroed(UMD12_HCMD_SCRATCH_BYTES, 16_u64)
  sess_ptr = wheap.win_heap_alloc_zeroed(Mem.size_of[Umd12ShmSession](), 8_u64)
  rpc_lock_ptr = wheap.win_heap_alloc_zeroed(64_u64, 64_u64)
  if Ffi.null?(hcmd_buf) || Ffi.null?(sess_ptr) || Ffi.null?(rpc_lock_ptr)
    wheap.win_heap_free(hcmd_buf, UMD12_HCMD_SCRATCH_BYTES, 16_u64) if !Ffi.null?(hcmd_buf)
    wheap.win_heap_free(sess_ptr, Mem.size_of[Umd12ShmSession](), 8_u64) if !Ffi.null?(sess_ptr)
    wheap.win_heap_free(rpc_lock_ptr, 64_u64, 64_u64) if !Ffi.null?(rpc_lock_ptr)
    if sync_slot != wabi.DMA_SYNC_SLOT_NONE
      _ = tr.escape_free_sync_slot!(pfn_escape_cb, h_rt_adapter, h_rt_device, Ffi.null, sync_slot)
    end
    transport.detach_via_escape!(pfn_escape_cb, h_rt_adapter, h_rt_device, Ffi.null)
    return Ffi.null
  end
  transport.set_rpc_lock_addr!(wheap.fs_ptr_to_u64(rpc_lock_ptr))

  dev_slot: UInt8 = if transport.queue_id < 254_u32 then (transport.queue_id + 1_u32).to_u8 else 1_u8 end
  mut rec = vkw.HcmdRecorder.create(hcmd_buf, UMD12_HCMD_SCRATCH_BYTES, false)
  _ = rec.begin!
  mut sess = Umd12ShmSession.new(
    attached: true, pfn_escape_cb: pfn_escape_cb, h_rt_adapter: h_rt_adapter, h_rt_device: h_rt_device,
    rpc_lock_ptr: rpc_lock_ptr, vk: vgc.VkGpuClient.create(transport, dev_slot), hcmd_buf_ptr: hcmd_buf, hcmd_rec: rec,
    sync_slot: sync_slot, fence_h: 0_u64, fence_epoch: 0_u64, empty_layout_h: 0_u64,
    has_pending_cmds: false, submitted_batches: 0_u64
  )
  if sess.vk.init_vk_session!(3_u32) == vgw.VK_SUCCESS
    mut h: UInt64 = 0_u64
    if sess.vk.create_fence!(false, vgw.VK_SYNC_SLOT_NONE, mut h) == vgw.VK_SUCCESS
      sess.fence_h = h
    end
    if sess.vk.create_pipeline_layout!(0_u32, Ffi.null, 0_u32, Ffi.null, 0_u32, mut h) == vgw.VK_SUCCESS
      sess.empty_layout_h = h
    end
  end
  store_session!(sess_ptr, sess)
  sess_ptr
end

# ============================================================================
# 1. Real Host-GPU Vulkan 1.3 Resource, Shader & Pipeline Creation/Destruction
# ============================================================================

pub trusted def umd12_gpu_create_texture2d!(
  sess_ptr: RawPtr, w: UInt32, h: UInt32, vk_fmt: Int32,
  out_img: RawPtr, out_mem: RawPtr, out_iv: RawPtr
) -> Bool
  return false if Ffi.null?(sess_ptr) || Ffi.null?(out_img) || Ffi.null?(out_mem) || Ffi.null?(out_iv) || w == 0_u32 || h == 0_u32
  mut s = load_session(sess_ptr)
  return false if !s.vk.alive?
  eff_fmt = if vk_fmt == 0_i32 then 37_i32 else vk_fmt end
  usage = vgw.VK_IMAGE_USAGE_COLOR_ATTACHMENT | vgw.VK_IMAGE_USAGE_TRANSFER_SRC | vgw.VK_IMAGE_USAGE_TRANSFER_DST | vgw.VK_IMAGE_USAGE_SAMPLED
  mut img_h: UInt64 = 0_u64
  if s.vk.create_image!(0_u32, 1_i32, eff_fmt, w, h, 1_u32, 1_u32, 1_u32, 1_u32, 0_i32, usage, 0_i32, mut img_h) != vgw.VK_SUCCESS
    store_session!(sess_ptr, s); return false
  end
  mut ireqs = vgw.VkMemReqs.empty
  if s.vk.get_image_mem_reqs!(img_h, mut ireqs) != vgw.VK_SUCCESS
    _ = s.vk.destroy_image!(img_h); store_session!(sess_ptr, s); return false
  end
  imt = s.vk.find_device_local_mt(ireqs.memory_type_bits)
  mut mem_h: UInt64 = 0_u64
  if s.vk.allocate_memory!(ireqs.size, imt, 0_u32, img_h, 0_u64, mut mem_h) != vgw.VK_SUCCESS ||
     s.vk.bind_image_memory2!(img_h, mem_h, 0_u64) != vgw.VK_SUCCESS
    _ = s.vk.free_memory!(mem_h) if mem_h != 0_u64
    _ = s.vk.destroy_image!(img_h); store_session!(sess_ptr, s); return false
  end
  mut iv_h: UInt64 = 0_u64
  if s.vk.create_image_view!(img_h, 1_i32, eff_fmt, vgw.VK_IMAGE_ASPECT_COLOR, 0_u32, 1_u32, 0_u32, 1_u32, mut iv_h) != vgw.VK_SUCCESS
    _ = s.vk.free_memory!(mem_h); _ = s.vk.destroy_image!(img_h); store_session!(sess_ptr, s); return false
  end
  store_session!(sess_ptr, s)
  Mem.volatile_write_u64(out_img, img_h)
  Mem.volatile_write_u64(out_mem, mem_h)
  Mem.volatile_write_u64(out_iv, iv_h)
  true
end

pub trusted def umd12_gpu_destroy_texture2d!(sess_ptr: RawPtr, img_h: UInt64, mem_h: UInt64, iv_h: UInt64)
  return if Ffi.null?(sess_ptr)
  mut s = load_session(sess_ptr)
  if s.vk.alive?
    if iv_h != 0_u64 then _ = s.vk.destroy_image_view!(iv_h) end
    if img_h != 0_u64 then _ = s.vk.destroy_image!(img_h) end
    if mem_h != 0_u64 then _ = s.vk.free_memory!(mem_h) end
    store_session!(sess_ptr, s)
  end
end

pub trusted def umd12_gpu_create_buffer!(
  sess_ptr: RawPtr, byte_size: UInt64, out_buf: RawPtr, out_mem: RawPtr
) -> Bool
  return false if Ffi.null?(sess_ptr) || Ffi.null?(out_buf) || Ffi.null?(out_mem) || byte_size == 0_u64
  mut s = load_session(sess_ptr)
  return false if !s.vk.alive?
  usage = vgw.VK_BUFFER_USAGE_TRANSFER_SRC | vgw.VK_BUFFER_USAGE_TRANSFER_DST |
          vgw.VK_BUFFER_USAGE_VERTEX_BUFFER | vgw.VK_BUFFER_USAGE_INDEX_BUFFER | vgw.VK_BUFFER_USAGE_UNIFORM_BUFFER
  mut buf_h: UInt64 = 0_u64
  if s.vk.create_buffer!(byte_size, usage, 0_u32, mut buf_h) != vgw.VK_SUCCESS
    store_session!(sess_ptr, s); return false
  end
  mut breqs = vgw.VkMemReqs.empty
  if s.vk.get_buffer_mem_reqs!(buf_h, mut breqs) != vgw.VK_SUCCESS
    _ = s.vk.destroy_buffer!(buf_h); store_session!(sess_ptr, s); return false
  end
  bmt = s.vk.find_host_visible_mt(breqs.memory_type_bits)
  mut mem_h: UInt64 = 0_u64
  if s.vk.allocate_memory!(breqs.size, bmt, 0_u32, 0_u64, buf_h, mut mem_h) != vgw.VK_SUCCESS ||
     s.vk.bind_buffer_memory2!(buf_h, mem_h, 0_u64) != vgw.VK_SUCCESS
    _ = s.vk.free_memory!(mem_h) if mem_h != 0_u64
    _ = s.vk.destroy_buffer!(buf_h); store_session!(sess_ptr, s); return false
  end
  store_session!(sess_ptr, s)
  Mem.volatile_write_u64(out_buf, buf_h)
  Mem.volatile_write_u64(out_mem, mem_h)
  true
end

pub trusted def umd12_gpu_destroy_buffer!(sess_ptr: RawPtr, buf_h: UInt64, mem_h: UInt64)
  return if Ffi.null?(sess_ptr)
  mut s = load_session(sess_ptr)
  if s.vk.alive?
    if buf_h != 0_u64 then _ = s.vk.destroy_buffer!(buf_h) end
    if mem_h != 0_u64 then _ = s.vk.free_memory!(mem_h) end
    store_session!(sess_ptr, s)
  end
end

pub trusted def umd12_gpu_read_mem!(sess_ptr: RawPtr, mem_h: UInt64, offset: UInt64, dst_ptr: RawPtr, byte_len: UInt64) -> Bool
  return false if Ffi.null?(sess_ptr) || mem_h == 0_u64 || Ffi.null?(dst_ptr) || byte_len == 0_u64
  mut s = load_session(sess_ptr)
  return false if !s.vk.alive?
  # `VkGpuClient.read_memory_range!` chunks to `safe_shm_io_chunk_bytes(h2g_cap, 8)` so
  # `8 + chunk <= h2g_cap / 2` (prevents 4 MiB+8B H2G BulkArena spill overflow on MapHeap).
  rc = s.vk.read_memory_range!(mem_h, offset, dst_ptr, byte_len)
  store_session!(sess_ptr, s)
  rc == vgw.VK_SUCCESS
end

pub trusted def umd12_gpu_write_mem!(sess_ptr: RawPtr, mem_h: UInt64, offset: UInt64, src_ptr: RawPtr, byte_len: UInt64) -> Bool
  return false if Ffi.null?(sess_ptr) || mem_h == 0_u64 || Ffi.null?(src_ptr) || byte_len == 0_u64
  mut s = load_session(sess_ptr)
  return false if !s.vk.alive?
  # `VkGpuClient.write_memory_range!` chunks to `safe_shm_io_chunk_bytes(g2h_cap, 20)` so
  # `20 + chunk <= g2h_cap / 2`.
  rc = s.vk.write_memory_range!(mem_h, offset, src_ptr, byte_len)
  store_session!(sess_ptr, s)
  rc == vgw.VK_SUCCESS
end

pub trusted def umd12_gpu_create_shader!(sess_ptr: RawPtr, spv_ptr: RawPtr, spv_len: UInt64) -> UInt64
  return 0_u64 if Ffi.null?(sess_ptr) || Ffi.null?(spv_ptr) || spv_len < 20_u64
  mut s = load_session(sess_ptr)
  return 0_u64 if !s.vk.alive?
  mut h: UInt64 = 0_u64
  rc = s.vk.create_shader_module_cached!(spv_ptr, spv_len, mut h)
  store_session!(sess_ptr, s)
  if rc == vgw.VK_SUCCESS then h else 0_u64 end
end

pub trusted def umd12_gpu_destroy_shader!(sess_ptr: RawPtr, sh_h: UInt64)
  return if Ffi.null?(sess_ptr) || sh_h == 0_u64
  mut s = load_session(sess_ptr)
  if s.vk.alive?
    _ = s.vk.destroy_shader_module!(sh_h)
    store_session!(sess_ptr, s)
  end
end

pub trusted def umd12_gpu_create_gfx_pso!(sess_ptr: RawPtr, vs_h: UInt64, ps_h: UInt64, rtv_vk_fmt: Int32) -> UInt64
  return 0_u64 if Ffi.null?(sess_ptr) || vs_h == 0_u64 || ps_h == 0_u64
  mut s = load_session(sess_ptr)
  return 0_u64 if !s.vk.alive? || s.empty_layout_h == 0_u64
  eff_fmt = if rtv_vk_fmt == 0_i32 then 37_i32 else rtv_vk_fmt end
  spec = vgw.VkGfxPipelineDynSpec.create(vs_h, ps_h, s.empty_layout_h, eff_fmt)
  mut pipe_h: UInt64 = 0_u64
  rc = s.vk.create_graphics_pipeline_dyn!(spec, mut pipe_h)
  store_session!(sess_ptr, s)
  if rc == vgw.VK_SUCCESS then pipe_h else 0_u64 end
end

pub trusted def umd12_gpu_destroy_pso!(sess_ptr: RawPtr, pipe_h: UInt64)
  return if Ffi.null?(sess_ptr) || pipe_h == 0_u64
  mut s = load_session(sess_ptr)
  if s.vk.alive?
    _ = s.vk.destroy_pipeline!(pipe_h)
    store_session!(sess_ptr, s)
  end
end

# ============================================================================
# 2. Real Host-GPU HCMD Recording & Synchronous Execution (RTX A5000)
# ============================================================================

pub trusted def umd12_gpu_clear_rtv!(
  sess_ptr: RawPtr, img_h: UInt64, old_lay: UInt32,
  r_bits: UInt32, g_bits: UInt32, b_bits: UInt32, a_bits: UInt32
) -> UInt32
  return old_lay if Ffi.null?(sess_ptr) || img_h == 0_u64
  mut s = load_session(sess_ptr)
  return old_lay if !s.vk.alive?
  if s.has_pending_cmds && s.hcmd_rec.byte_len + 512_u64 > UMD12_HCMD_SCRATCH_BYTES
    _ = submit_and_wait_session!(mut s)
  end
  src_st = if old_lay == vgw.VK_IMAGE_LAYOUT_UNDEFINED then STAGE_TOP_OF_PIPE else STAGE_COLOR_ATT_OUT | STAGE_TRANSFER end
  src_ac = if old_lay == vgw.VK_IMAGE_LAYOUT_UNDEFINED then 0_u64 else ACCESS_COLOR_ATT_RW | ACCESS_TRANSFER_READ | ACCESS_TRANSFER_WRITE end
  _ = s.hcmd_rec.cmd_pipeline_barrier2_image64!(
    src_st, src_ac, STAGE_TRANSFER, ACCESS_TRANSFER_WRITE,
    img_h, old_lay, vgw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    vgw.VK_IMAGE_ASPECT_COLOR, 0_u32, 1_u32, 0_u32, 1_u32
  )
  _ = s.hcmd_rec.cmd_clear_color_image!(
    img_h, vgw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    r_bits, g_bits, b_bits, a_bits, vgw.VK_IMAGE_ASPECT_COLOR, 0_u32, 1_u32, 0_u32, 1_u32
  )
  s.has_pending_cmds = true
  store_session!(sess_ptr, s)
  vgw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
end

pub trusted def umd12_gpu_draw_instanced!(
  sess_ptr: RawPtr, pipe_h: UInt64, img_h: UInt64, iv_h: UInt64, old_lay: UInt32,
  rt_w: UInt32, rt_h: UInt32,
  vp_x_b: UInt32, vp_y_b: UInt32, vp_w_b: UInt32, vp_h_b: UInt32, min_d_b: UInt32, max_d_b: UInt32,
  sc_l: Int32, sc_t: Int32, sc_r: Int32, sc_b: Int32,
  vtx_cnt: UInt32, inst_cnt: UInt32, start_vtx: UInt32, start_inst: UInt32
) -> UInt32
  return old_lay if Ffi.null?(sess_ptr) || pipe_h == 0_u64 || img_h == 0_u64 || iv_h == 0_u64
  mut s = load_session(sess_ptr)
  return old_lay if !s.vk.alive?
  if s.has_pending_cmds && s.hcmd_rec.byte_len + 512_u64 > UMD12_HCMD_SCRATCH_BYTES
    _ = submit_and_wait_session!(mut s)
  end
  src_st = if old_lay == vgw.VK_IMAGE_LAYOUT_UNDEFINED then STAGE_TOP_OF_PIPE else STAGE_COLOR_ATT_OUT | STAGE_TRANSFER end
  src_ac = if old_lay == vgw.VK_IMAGE_LAYOUT_UNDEFINED then 0_u64 else ACCESS_COLOR_ATT_RW | ACCESS_TRANSFER_READ | ACCESS_TRANSFER_WRITE end
  _ = s.hcmd_rec.cmd_pipeline_barrier2_image64!(
    src_st, src_ac, STAGE_COLOR_ATT_OUT, ACCESS_COLOR_ATT_RW,
    img_h, old_lay, vgw.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    vgw.VK_IMAGE_ASPECT_COLOR, 0_u32, 1_u32, 0_u32, 1_u32
  )
  _ = s.hcmd_rec.cmd_begin_rendering_1rt!(
    0_i32, 0_i32, rt_w, rt_h, iv_h, 0_u32, 0_u32,
    0_u32, 0_u32, 0_u32, 0_u32, 0_u64, 2_u32, 1_u32, 0_u32, 0_u32
  )
  _ = s.hcmd_rec.cmd_bind_pipeline!(0_u32, pipe_h)
  # D3D12 Y-up NDC -> Vulkan negative viewport height (y_vk = vp_y + vp_h, h_vk = -vp_h)
  vy = bits_to_f32(vp_y_b)
  vh = bits_to_f32(vp_h_b)
  vk_y = f32_to_bits(vy + vh)
  vk_h = f32_to_bits(0.0_f32 - vh)
  _ = s.hcmd_rec.cmd_set_viewport!(0_u16, vp_x_b, vk_y, vp_w_b, vk_h, min_d_b, max_d_b)
  # Vulkan VUID-00595 requires VkRect2D.offset.{x,y} >= 0
  sx: Int32 = if sc_l < 0_i32 then 0_i32 else sc_l end
  sy: Int32 = if sc_t < 0_i32 then 0_i32 else sc_t end
  sw: UInt32 = if sc_r > sx then (sc_r - sx).to_u32 else rt_w end
  sh: UInt32 = if sc_b > sy then (sc_b - sy).to_u32 else rt_h end
  _ = s.hcmd_rec.cmd_set_scissor!(0_u16, sx, sy, sw, sh)
  _ = s.hcmd_rec.cmd_draw!(vtx_cnt, inst_cnt, start_vtx, start_inst)
  _ = s.hcmd_rec.cmd_end_rendering!
  s.has_pending_cmds = true
  store_session!(sess_ptr, s)
  vgw.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
end

pub trusted def umd12_gpu_copy_img_to_buf!(
  sess_ptr: RawPtr, src_img: UInt64, src_lay: UInt32, dst_buf: UInt64,
  dst_off: UInt64, buf_row_len: UInt32, src_x: Int32, src_y: Int32, w: UInt32, h: UInt32
) -> UInt32
  return src_lay if Ffi.null?(sess_ptr) || src_img == 0_u64 || dst_buf == 0_u64 || w == 0_u32 || h == 0_u32
  mut s = load_session(sess_ptr)
  return src_lay if !s.vk.alive?
  if s.has_pending_cmds && s.hcmd_rec.byte_len + 512_u64 > UMD12_HCMD_SCRATCH_BYTES
    _ = submit_and_wait_session!(mut s)
  end
  src_st = if src_lay == vgw.VK_IMAGE_LAYOUT_UNDEFINED then STAGE_TOP_OF_PIPE else STAGE_COLOR_ATT_OUT | STAGE_TRANSFER end
  src_ac = if src_lay == vgw.VK_IMAGE_LAYOUT_UNDEFINED then 0_u64 else ACCESS_COLOR_ATT_RW | ACCESS_TRANSFER_READ | ACCESS_TRANSFER_WRITE end
  _ = s.hcmd_rec.cmd_pipeline_barrier2_image64!(
    src_st, src_ac, STAGE_TRANSFER, ACCESS_TRANSFER_READ,
    src_img, src_lay, vgw.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
    vgw.VK_IMAGE_ASPECT_COLOR, 0_u32, 1_u32, 0_u32, 1_u32
  )
  _ = s.hcmd_rec.cmd_copy_image_to_buffer2!(
    src_img, vgw.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst_buf,
    dst_off, buf_row_len, h, vgw.VK_IMAGE_ASPECT_COLOR, 0_u32, 0_u32, 1_u32,
    src_x, src_y, 0_i32, w, h, 1_u32
  )
  _ = s.hcmd_rec.cmd_pipeline_barrier2_global64!(STAGE_TRANSFER, ACCESS_TRANSFER_WRITE, STAGE_HOST, ACCESS_HOST_READ)
  s.has_pending_cmds = true
  store_session!(sess_ptr, s)
  vgw.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
end

pub trusted def umd12_gpu_copy_buf_to_img!(
  sess_ptr: RawPtr, src_buf: UInt64, src_off: UInt64, buf_row_len: UInt32,
  dst_img: UInt64, dst_lay: UInt32, dst_x: Int32, dst_y: Int32, w: UInt32, h: UInt32
) -> UInt32
  return dst_lay if Ffi.null?(sess_ptr) || src_buf == 0_u64 || dst_img == 0_u64 || w == 0_u32 || h == 0_u32
  mut s = load_session(sess_ptr)
  return dst_lay if !s.vk.alive?
  if s.has_pending_cmds && s.hcmd_rec.byte_len + 512_u64 > UMD12_HCMD_SCRATCH_BYTES
    _ = submit_and_wait_session!(mut s)
  end
  src_st = if dst_lay == vgw.VK_IMAGE_LAYOUT_UNDEFINED then STAGE_TOP_OF_PIPE else STAGE_COLOR_ATT_OUT | STAGE_TRANSFER end
  src_ac = if dst_lay == vgw.VK_IMAGE_LAYOUT_UNDEFINED then 0_u64 else ACCESS_COLOR_ATT_RW | ACCESS_TRANSFER_READ | ACCESS_TRANSFER_WRITE end
  _ = s.hcmd_rec.cmd_pipeline_barrier2_image64!(
    src_st, src_ac, STAGE_TRANSFER, ACCESS_TRANSFER_WRITE,
    dst_img, dst_lay, vgw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    vgw.VK_IMAGE_ASPECT_COLOR, 0_u32, 1_u32, 0_u32, 1_u32
  )
  _ = s.hcmd_rec.cmd_copy_buffer_to_image2!(
    src_buf, dst_img, vgw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    src_off, buf_row_len, h, vgw.VK_IMAGE_ASPECT_COLOR, 0_u32, 0_u32, 1_u32,
    dst_x, dst_y, 0_i32, w, h, 1_u32
  )
  s.has_pending_cmds = true
  store_session!(sess_ptr, s)
  vgw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
end

pub trusted def umd12_gpu_copy_img!(
  sess_ptr: RawPtr, src_img: UInt64, src_lay: UInt32, dst_img: UInt64, dst_lay: UInt32,
  src_x: Int32, src_y: Int32, dst_x: Int32, dst_y: Int32, w: UInt32, h: UInt32
) -> Bool
  return false if Ffi.null?(sess_ptr) || src_img == 0_u64 || dst_img == 0_u64 || w == 0_u32 || h == 0_u32
  mut s = load_session(sess_ptr)
  return false if !s.vk.alive?
  if s.has_pending_cmds && s.hcmd_rec.byte_len + 512_u64 > UMD12_HCMD_SCRATCH_BYTES
    _ = submit_and_wait_session!(mut s)
  end
  s_src_st = if src_lay == vgw.VK_IMAGE_LAYOUT_UNDEFINED then STAGE_TOP_OF_PIPE else STAGE_COLOR_ATT_OUT | STAGE_TRANSFER end
  s_src_ac = if src_lay == vgw.VK_IMAGE_LAYOUT_UNDEFINED then 0_u64 else ACCESS_COLOR_ATT_RW | ACCESS_TRANSFER_READ | ACCESS_TRANSFER_WRITE end
  d_src_st = if dst_lay == vgw.VK_IMAGE_LAYOUT_UNDEFINED then STAGE_TOP_OF_PIPE else STAGE_COLOR_ATT_OUT | STAGE_TRANSFER end
  d_src_ac = if dst_lay == vgw.VK_IMAGE_LAYOUT_UNDEFINED then 0_u64 else ACCESS_COLOR_ATT_RW | ACCESS_TRANSFER_READ | ACCESS_TRANSFER_WRITE end
  _ = s.hcmd_rec.cmd_pipeline_barrier2_image64!(
    s_src_st, s_src_ac, STAGE_TRANSFER, ACCESS_TRANSFER_READ,
    src_img, src_lay, vgw.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, vgw.VK_IMAGE_ASPECT_COLOR, 0_u32, 1_u32, 0_u32, 1_u32
  )
  _ = s.hcmd_rec.cmd_pipeline_barrier2_image64!(
    d_src_st, d_src_ac, STAGE_TRANSFER, ACCESS_TRANSFER_WRITE,
    dst_img, dst_lay, vgw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, vgw.VK_IMAGE_ASPECT_COLOR, 0_u32, 1_u32, 0_u32, 1_u32
  )
  _ = s.hcmd_rec.cmd_copy_image2!(
    src_img, vgw.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst_img, vgw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    vgw.VK_IMAGE_ASPECT_COLOR, 0_u32, 0_u32, 1_u32, src_x, src_y, 0_i32,
    vgw.VK_IMAGE_ASPECT_COLOR, 0_u32, 0_u32, 1_u32, dst_x, dst_y, 0_i32, w, h, 1_u32
  )
  s.has_pending_cmds = true
  store_session!(sess_ptr, s)
  true
end

pub trusted def umd12_gpu_copy_buf!(
  sess_ptr: RawPtr, src_buf: UInt64, dst_buf: UInt64, src_off: UInt64, dst_off: UInt64, size: UInt64
) -> Bool
  return false if Ffi.null?(sess_ptr) || src_buf == 0_u64 || dst_buf == 0_u64 || size == 0_u64
  mut s = load_session(sess_ptr)
  return false if !s.vk.alive?
  if s.has_pending_cmds && s.hcmd_rec.byte_len + 512_u64 > UMD12_HCMD_SCRATCH_BYTES
    _ = submit_and_wait_session!(mut s)
  end
  _ = s.hcmd_rec.cmd_pipeline_barrier2_global64!(STAGE_TRANSFER, ACCESS_TRANSFER_WRITE, STAGE_TRANSFER, ACCESS_TRANSFER_READ | ACCESS_TRANSFER_WRITE)
  _ = s.hcmd_rec.cmd_copy_buffer2_one!(src_buf, dst_buf, src_off, dst_off, size)
  _ = s.hcmd_rec.cmd_pipeline_barrier2_global64!(STAGE_TRANSFER, ACCESS_TRANSFER_WRITE, STAGE_HOST, ACCESS_HOST_READ)
  s.has_pending_cmds = true
  store_session!(sess_ptr, s)
  true
end

pub trusted def umd12_gpu_submit_and_wait!(sess_ptr: RawPtr) -> Bool
  return false if Ffi.null?(sess_ptr)
  mut s = load_session(sess_ptr)
  ok = if s.vk.alive? then submit_and_wait_session!(mut s) else false end
  store_session!(sess_ptr, s)
  ok
end

# Flushes pending HCMD, emits optional OP_VK_SYNC_SHARED_SURFACE, and builds 48B HeliosDmaPrivateData token.
pub trusted def umd12_submit_batch!(
  sess_ptr: RawPtr, opcode: UInt32, flags: UInt32, global_surf_id: UInt64
) -> wabi.HeliosDmaPrivateData
  if Ffi.null?(sess_ptr)
    return wabi.HeliosDmaPrivateData.create(opcode, flags, 0_u64, 0_u64, global_surf_id, wabi.DMA_SYNC_SLOT_NONE, 0_u32)
  end
  mut s = load_session(sess_ptr)
  if !s.attached
    return wabi.HeliosDmaPrivateData.create(opcode, flags, 0_u64, 0_u64, global_surf_id, wabi.DMA_SYNC_SLOT_NONE, 0_u32)
  end
  if s.vk.alive? && s.has_pending_cmds
    _ = submit_and_wait_session!(mut s)
  end
  milestone = s.vk.tr.next_timeline_milestone!
  if s.vk.alive? && global_surf_id != 0_u64
    _ = s.vk.sync_shared_surface!(global_surf_id, s.vk.tr.host_sem_id, milestone)
  end
  tok = s.vk.tr.build_dma_sync_token(opcode, flags, global_surf_id, s.sync_slot)
  store_session!(sess_ptr, s)
  tok
end

# Sends OP_VK_IMPORT_SHARED_SURFACE (0x0161) when opening a cross-process NT handle resource.
pub trusted def umd12_import_shared_surface!(sess_ptr: RawPtr, _guest_img_h: UInt64, global_surf_id: UInt64) -> Int32
  return tr.SHM_TR_OK if Ffi.null?(sess_ptr) || global_surf_id == 0_u64
  mut s = load_session(sess_ptr)
  return tr.SHM_TR_OK if !s.attached
  mut out_rc = tr.SHM_TR_OK
  if s.vk.alive?
    mut img_h: UInt64 = 0_u64
    mut info = vkw.SharedSurfaceImportInfo.new(vk_result: 0_i32, width: 0_u32, height: 0_u32, vk_format: 0_i32, usage: 0_u32)
    vk_rc = s.vk.import_shared_surface!(global_surf_id, mut img_h, mut info)
    if vk_rc != vgw.VK_SUCCESS
      out_rc = tr.SHM_TR_ERR_HOST_ERROR
    end
  end
  store_session!(sess_ptr, s)
  out_rc
end

# O(1) lock-free read of host-completed monitored fence value from BAR4 HostStatusBlock sync_slot / CL3.
pub trusted def umd12_read_completed_fence(sess_ptr: RawPtr, fallback_val: UInt64) -> UInt64
  return fallback_val if Ffi.null?(sess_ptr)
  s = load_session(sess_ptr)
  return fallback_val if !s.attached
  if s.sync_slot != wabi.DMA_SYNC_SLOT_NONE && s.sync_slot < 480_u32
    v = s.vk.tr.read_sync_slot(s.sync_slot.to_u16)
    if v > fallback_val then v else fallback_val end
  else
    k = s.vk.tr.read_kmd_fence_completed
    if k > fallback_val then k else fallback_val end
  end
end

# Cleanly detaches Umd12ShmSession on DestroyDevice.
pub trusted def detach_umd12_shm_session!(sess_ptr: RawPtr)
  return if Ffi.null?(sess_ptr)
  mut s = load_session(sess_ptr)
  if s.attached
    if s.vk.alive?
      if s.empty_layout_h != 0_u64 then _ = s.vk.destroy_pipeline_layout!(s.empty_layout_h) end
      if s.fence_h != 0_u64 then _ = s.vk.destroy_fence!(s.fence_h) end
      _ = s.vk.destroy_vk_session!
    end
    if s.sync_slot != wabi.DMA_SYNC_SLOT_NONE
      _ = tr.escape_free_sync_slot!(s.pfn_escape_cb, s.h_rt_adapter, s.h_rt_device, Ffi.null, s.sync_slot)
    end
    s.vk.tr.detach_via_escape!(s.pfn_escape_cb, s.h_rt_adapter, s.h_rt_device, Ffi.null)
  end
  wheap.win_heap_free(s.hcmd_buf_ptr, UMD12_HCMD_SCRATCH_BYTES, 16_u64) if !Ffi.null?(s.hcmd_buf_ptr)
  wheap.win_heap_free(s.rpc_lock_ptr, 64_u64, 64_u64) if !Ffi.null?(s.rpc_lock_ptr)
  wheap.win_heap_free(sess_ptr, Mem.size_of[Umd12ShmSession](), 8_u64)
end

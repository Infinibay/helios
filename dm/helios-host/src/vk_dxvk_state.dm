# Helios Host — Per-Context DXVK 2.6+ Guest-Preassigned Handle Tables & Teardown
# Owns:    DxvkHandleTables, DxvkSwapchainEntry, DxvkShmSlabEntry, and dependency-ordered Vulkan teardown for DXVK contexts
# Flow:    session_resources.VmContextEntry -> vk_dxvk_state -> vk_dxvk_{res,desc,pipe,gfx_pipe,sync_wsi}
# Failure: context teardown destroys child objects strictly before parent images/pools/memory and frees all SHM super-slabs
# Debug:   O(1) open-addressed VkHandleMap per object class avoids O(N) scans across thousands of DXVK handles

module HeliosHostVkDxvkState

import vk_replay as replay
import vk_exec as vk_exec
import vk_dxvk_ffi as dffi
import present_ipc as pipc
import vram_ledger as ledger
import helios_shm.layout as shm_layout

pub struct DxvkShmSlabEntry
  super_slab_id: UInt16
  vk_memory: UInt64
  size: UInt64
end

pub struct DxvkSwapchainEntry
  alive: Bool
  guest_handle: UInt64
  surface_id: UInt64
  width: UInt32
  height: UInt32
  vk_format: Int32
  acquire_sync_slot: UInt16
  present_sync_slot: UInt16
  last_present_id: UInt64
  encode_done_val: UInt64
  image_handles: Array[UInt64]
  vk_images: Array[UInt64]
  vk_mems: Array[UInt64]
  mem_sizes: Array[UInt64]
  direct_exported: Bool
  export_buf: UInt64
  export_mem: UInt64
end

pub struct DxvkPendingSyncRetire
  vk_fence: UInt64
  fence_slot: UInt16
  fence_epoch: UInt64
  sem_vk: Array[UInt64]
  sem_slots: Array[UInt16]
  sem_vals: Array[UInt64]
end

pub struct DxvkHandleTables
  super_slab_size: UInt64
  super_slab_count: UInt32
  images: replay.VkHandleMap
  image_bound_mems: replay.VkHandleMap
  image_bound_mem_sizes: replay.VkHandleMap
  image_views: replay.VkHandleMap
  buffer_views: replay.VkHandleMap
  samplers: replay.VkHandleMap
  shaders: replay.VkHandleMap
  shader_req_sets: replay.VkHandleMap
  desc_set_layouts: replay.VkHandleMap
  desc_pools: replay.VkHandleMap
  desc_sets: replay.VkHandleMap
  pipeline_layouts: replay.VkHandleMap
  layout_set_counts: replay.VkHandleMap
  pipeline_caches: replay.VkHandleMap
  pipelines: replay.VkHandleMap
  render_passes: replay.VkHandleMap
  framebuffers: replay.VkHandleMap
  semaphores: replay.VkHandleMap
  sem_sync_slots: replay.VkHandleMap
  sem_is_timeline: replay.VkHandleMap
  events: replay.VkHandleMap
  query_pools: replay.VkHandleMap
  query_counts: replay.VkHandleMap
  ycbcr_conversions: replay.VkHandleMap
  shm_slabs: Array[DxvkShmSlabEntry]
  swapchains: Array[DxvkSwapchainEntry]
  pending_retires: Array[DxvkPendingSyncRetire]
  imported_shared_surfs: Array[UInt64]
  imported_shared_img_handles: Array[UInt64]
  imported_shared_sem_handles: Array[UInt64]
end

impl DxvkHandleTables
  pub def create -> DxvkHandleTables
    DxvkHandleTables.new(
      super_slab_size: 0_u64,
      super_slab_count: 0_u32,
      images: replay.VkHandleMap.create,
      image_bound_mems: replay.VkHandleMap.create,
      image_bound_mem_sizes: replay.VkHandleMap.create,
      image_views: replay.VkHandleMap.create,
      buffer_views: replay.VkHandleMap.create,
      samplers: replay.VkHandleMap.create,
      shaders: replay.VkHandleMap.create,
      shader_req_sets: replay.VkHandleMap.create,
      desc_set_layouts: replay.VkHandleMap.create,
      desc_pools: replay.VkHandleMap.create,
      desc_sets: replay.VkHandleMap.create,
      pipeline_layouts: replay.VkHandleMap.create,
      layout_set_counts: replay.VkHandleMap.create,
      pipeline_caches: replay.VkHandleMap.create,
      pipelines: replay.VkHandleMap.create,
      render_passes: replay.VkHandleMap.create,
      framebuffers: replay.VkHandleMap.create,
      semaphores: replay.VkHandleMap.create,
      sem_sync_slots: replay.VkHandleMap.create,
      sem_is_timeline: replay.VkHandleMap.create,
      events: replay.VkHandleMap.create,
      query_pools: replay.VkHandleMap.create,
      query_counts: replay.VkHandleMap.create,
      ycbcr_conversions: replay.VkHandleMap.create,
      shm_slabs: Array[DxvkShmSlabEntry].new,
      swapchains: Array[DxvkSwapchainEntry].new,
      pending_retires: Array[DxvkPendingSyncRetire].new,
      imported_shared_surfs: Array[UInt64].new,
      imported_shared_img_handles: Array[UInt64].new,
      imported_shared_sem_handles: Array[UInt64].new
    )
  end

  pub def find_shm_slab(slab_id: UInt16) -> Option[UInt64]
    for i in 0_u64...@shm_slabs.size
      if @shm_slabs[i].super_slab_id == slab_id
        return Some(@shm_slabs[i].vk_memory)
      end
    end
    None
  end

  pub def find_swapchain_idx(guest_h: UInt64) -> Option[UInt64]
    for i in 0_u64...@swapchains.size
      if @swapchains[i].alive && @swapchains[i].guest_handle == guest_h
        return Some(i)
      end
    end
    None
  end

  pub def scrub_pending_fence!(vk_fence: UInt64)
    return if vk_fence == 0_u64 || @pending_retires.size == 0_u64
    mut keep = Array[DxvkPendingSyncRetire].new
    for i in 0_u64...@pending_retires.size
      e = @pending_retires[i]
      nf = if e.vk_fence == vk_fence then 0_u64 else e.vk_fence end
      ns = if e.vk_fence == vk_fence then 0xFFFF_u16 else e.fence_slot end
      if nf != 0_u64 || e.sem_vk.size > 0_u64
        keep.push!(DxvkPendingSyncRetire.new(vk_fence: nf, fence_slot: ns, fence_epoch: e.fence_epoch, sem_vk: e.sem_vk, sem_slots: e.sem_slots, sem_vals: e.sem_vals))
      end
    end
    @pending_retires = take keep
  end

  pub def scrub_pending_semaphore!(vk_sem: UInt64)
    return if vk_sem == 0_u64 || @pending_retires.size == 0_u64
    mut keep = Array[DxvkPendingSyncRetire].new
    for i in 0_u64...@pending_retires.size
      e = @pending_retires[i]
      mut svk = Array[UInt64].new; mut ssl = Array[UInt16].new; mut sva = Array[UInt64].new
      for j in 0_u64...e.sem_vk.size
        if e.sem_vk[j] != vk_sem
          svk.push!(e.sem_vk[j]); ssl.push!(e.sem_slots[j]); sva.push!(e.sem_vals[j])
        end
      end
      if e.vk_fence != 0_u64 || svk.size > 0_u64
        keep.push!(DxvkPendingSyncRetire.new(vk_fence: e.vk_fence, fence_slot: e.fence_slot, fence_epoch: e.fence_epoch, sem_vk: take svk, sem_slots: take ssl, sem_vals: take sva))
      end
    end
    @pending_retires = take keep
  end
end

pub def sb_reset_slot!(sb: Option[shm_layout.StatusBlockView], slot: UInt16, val: UInt64)
  return if slot >= 480_u16
  match sb
    when Some(sv) then mut s = sv; _ = s.reset_sync_slot!(slot, val)
    when None     then ()
  end
end

pub def sb_write_slot!(sb: Option[shm_layout.StatusBlockView], slot: UInt16, val: UInt64)
  return if slot >= 480_u16
  match sb
    when Some(sv) then mut s = sv; _ = s.write_sync_slot!(slot, val)
    when None     then ()
  end
end

pub def destroy_dxvk_swapchain_entry!(
  vm_id: StrView,
  mut sc: DxvkSwapchainEntry,
  mut vk_dev: vk_exec.VkExecDevice,
  mut wsi_pool: pipc.WsiSyncSlotPool,
  mut vram: ledger.HeliosVramLedger,
  sb: Option[shm_layout.StatusBlockView]
)
  return if !sc.alive
  sc.alive = false
  if vk_dev.alive?
    for i in 0_u64...sc.vk_images.size
      if sc.vk_images[i] != 0_u64 then vk_dev.destroy_image!(sc.vk_images[i]) end
      sc.vk_images[i] = 0_u64
    end
    for i in 0_u64...sc.vk_mems.size
      if sc.vk_mems[i] != 0_u64 then vk_dev.free_memory!(sc.vk_mems[i]) end
      sc.vk_mems[i] = 0_u64
      if i < sc.mem_sizes.size && sc.mem_sizes[i] > 0_u64
        _ = vram.release!(vm_id, sc.mem_sizes[i])
        sc.mem_sizes[i] = 0_u64
      end
    end
    if sc.export_buf != 0_u64 || sc.export_mem != 0_u64
      vk_dev.destroy_exported_linear_surface!(sc.export_buf, sc.export_mem)
      sc.export_buf = 0_u64; sc.export_mem = 0_u64
    end
  end
  sc.direct_exported = false
  _ = wsi_pool.free_pair!(pipc.WsiSyncPair.new(acquire_slot: sc.acquire_sync_slot, present_slot: sc.present_sync_slot))
  match sb
    when Some(sv) then _ = vram.mirror_to_status_block(vm_id, sv)
    when None     then ()
  end
end

pub def destroy_all_dxvk_tables!(
  vm_id: StrView,
  mut tbl: DxvkHandleTables,
  mut vk_dev: vk_exec.VkExecDevice,
  mut wsi_pool: pipc.WsiSyncSlotPool,
  mut vram: ledger.HeliosVramLedger,
  sb: Option[shm_layout.StatusBlockView]
)
  for si in 0_u64...tbl.swapchains.size
    if tbl.swapchains[si].alive
      # Clear swapchain image handles from `images` map so they are not double-destroyed below.
      for ih in 0_u64...tbl.swapchains[si].image_handles.size
        _ = tbl.images.remove_val!(tbl.swapchains[si].image_handles[ih])
      end
      destroy_dxvk_swapchain_entry!(vm_id, mut tbl.swapchains[si], mut vk_dev, mut wsi_pool, mut vram, sb)
    end
  end
  return if !vk_dev.alive?
  dev_ptr = vk_dev.device_ptr
  fbs = tbl.framebuffers.collect_non_zero_vals
  for i in 0_u64...fbs.size
    vk_dev.destroy_framebuffer!(fbs[i])
  end
  pipes = tbl.pipelines.collect_non_zero_vals
  for i in 0_u64...pipes.size
    vk_dev.destroy_pipeline!(pipes[i])
  end
  pls = tbl.pipeline_layouts.collect_non_zero_vals
  for i in 0_u64...pls.size
    vk_dev.destroy_pipeline_layout!(pls[i])
  end
  pcs = tbl.pipeline_caches.collect_non_zero_vals
  for i in 0_u64...pcs.size
    dffi.destroy_pipeline_cache_raw!(dev_ptr, pcs[i])
  end
  rps = tbl.render_passes.collect_non_zero_vals
  for i in 0_u64...rps.size
    vk_dev.destroy_render_pass!(rps[i])
  end
  dps = tbl.desc_pools.collect_non_zero_vals
  for i in 0_u64...dps.size
    vk_dev.destroy_descriptor_pool!(dps[i])
  end
  dsls = tbl.desc_set_layouts.collect_non_zero_vals
  for i in 0_u64...dsls.size
    vk_dev.destroy_descriptor_set_layout!(dsls[i])
  end
  shs = tbl.shaders.collect_non_zero_vals
  for i in 0_u64...shs.size
    vk_dev.destroy_shader_module!(shs[i])
  end
  samps = tbl.samplers.collect_non_zero_vals
  for i in 0_u64...samps.size
    vk_dev.destroy_sampler!(samps[i])
  end
  ycbcrs = tbl.ycbcr_conversions.collect_non_zero_vals
  for i in 0_u64...ycbcrs.size
    dffi.destroy_sampler_ycbcr_conversion_raw!(dev_ptr, ycbcrs[i])
  end
  ivs = tbl.image_views.collect_non_zero_vals
  for i in 0_u64...ivs.size
    vk_dev.destroy_image_view!(ivs[i])
  end
  bvs = tbl.buffer_views.collect_non_zero_vals
  for i in 0_u64...bvs.size
    dffi.destroy_buffer_view_raw!(dev_ptr, bvs[i])
  end
  imgs = tbl.images.collect_non_zero_vals
  for i in 0_u64...imgs.size
    vk_dev.destroy_image!(imgs[i])
  end
  evs = tbl.events.collect_non_zero_vals
  for i in 0_u64...evs.size
    vk_dev.destroy_event!(evs[i])
  end
  qps = tbl.query_pools.collect_non_zero_vals
  for i in 0_u64...qps.size
    vk_dev.destroy_query_pool!(qps[i])
  end
  sems = tbl.semaphores.collect_non_zero_vals
  for i in 0_u64...sems.size
    vk_dev.destroy_semaphore!(sems[i])
  end
  for i in 0_u64...tbl.shm_slabs.size
    if tbl.shm_slabs[i].vk_memory != 0_u64
      vk_dev.free_memory!(tbl.shm_slabs[i].vk_memory)
      tbl.shm_slabs[i].vk_memory = 0_u64
    end
  end
  tbl = DxvkHandleTables.create
end

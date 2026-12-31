# Helios Host — Per-Context Virtual GPU Resource Tables & Dependency-Ordered Teardown
# Owns:    Buffer/Memory/Shader/Image/Fence/VkObj/ICD resource structs, VmContextEntry, deterministic Vulkan object cleanup
# Flow:    session -> session_resources.{VmContextEntry, release_vm_context!} -> vk_exec / vram_ledger / present_ipc
# Failure: context teardown waits device_wait_idle, destroys child handles strictly before freeing VkDeviceMemory & releasing VRAM quotas
# Debug:   HELIOS_DEBUG=gpu traces context teardown and VRAM reclamation via helios_proto.debug_trace

module HeliosHostSessionResources

import helios_proto.handle as handle
import helios_proto.present as present
import helios_shm.layout as shm_layout
import slab as slab
import vram_ledger as ledger
import present_ipc as pipc
import vk_exec as vk_exec
import vk_dxvk_state as dxstate

pub struct BufferResource
  size: UInt64
  sanitized_usage: UInt32
  flags: UInt32
  bound_memory: UInt64
  vk_handle: UInt64
end

impl Clone for BufferResource
  pub def clone -> BufferResource
    BufferResource.new(
      size: @size,
      sanitized_usage: @sanitized_usage,
      flags: @flags,
      bound_memory: @bound_memory,
      vk_handle: @vk_handle
    )
  end
end

pub struct MemoryResource
  size: UInt64
  is_device_local: Bool
  is_host_visible: Bool
  zero_initialized: Bool
  vk_handle: UInt64
  owned_by_shared: Bool
end

impl Clone for MemoryResource
  pub def clone -> MemoryResource
    MemoryResource.new(
      size: @size,
      is_device_local: @is_device_local,
      is_host_visible: @is_host_visible,
      zero_initialized: @zero_initialized,
      vk_handle: @vk_handle,
      owned_by_shared: @owned_by_shared
    )
  end
end

pub struct ShaderResource
  blake3_hash: FixedArray[UInt8, 32]
  word_count: UInt64
  vk_handle: UInt64
end

impl Clone for ShaderResource
  pub def clone -> ShaderResource
    ShaderResource.new(
      blake3_hash: @blake3_hash,
      word_count: @word_count,
      vk_handle: @vk_handle
    )
  end
end

pub struct ImageResource
  width: UInt32
  height: UInt32
  vk_format: UInt32
  usage: UInt32
  bound_memory: UInt64
  vk_handle: UInt64
end

impl Clone for ImageResource
  pub def clone -> ImageResource
    ImageResource.new(
      width: @width,
      height: @height,
      vk_format: @vk_format,
      usage: @usage,
      bound_memory: @bound_memory,
      vk_handle: @vk_handle
    )
  end
end

pub struct FenceResource
  signaled: Bool
  vk_handle: UInt64
end

impl Clone for FenceResource
  pub def clone -> FenceResource
    FenceResource.new(signaled: @signaled, vk_handle: @vk_handle)
  end
end

pub struct VkObjResource
  vk_handle: UInt64
end

impl Clone for VkObjResource
  pub def clone -> VkObjResource
    VkObjResource.new(vk_handle: @vk_handle)
  end
end

pub struct IcdBufferEntry
  guest_handle: UInt64
  alive: Bool
  size: UInt64
  sanitized_usage: UInt32
  flags: UInt32
  bound_memory: UInt64
  vk_handle: UInt64
end

pub struct IcdMemoryEntry
  guest_handle: UInt64
  alive: Bool
  size: UInt64
  is_device_local: Bool
  is_host_visible: Bool
  zero_initialized: Bool
  is_shm_suballoc: Bool
  shm_slab_offset: UInt64
  vk_handle: UInt64
  owned_by_shared: Bool
end

pub struct IcdFenceEntry
  guest_handle: UInt64
  alive: Bool
  signaled: Bool
  sync_slot: UInt16
  pending_epoch: UInt64
  vk_handle: UInt64
end

pub struct VmContextEntry
  alive: Bool
  icd_wire_mode: Bool
  created_via_ctrl_context: Bool
  dxvk_proto_mode: Bool
  context_id: UInt64
  device_slot: UInt8
  owner_group_id: UInt64
  app_name: String
  api_version: UInt32
  buffers: slab.GenSlab[BufferResource]
  memories: slab.GenSlab[MemoryResource]
  images: slab.GenSlab[ImageResource]
  image_views: slab.GenSlab[VkObjResource]
  samplers: slab.GenSlab[VkObjResource]
  shaders: slab.GenSlab[ShaderResource]
  desc_set_layouts: slab.GenSlab[VkObjResource]
  desc_pools: slab.GenSlab[VkObjResource]
  desc_sets: slab.GenSlab[VkObjResource]
  pipeline_layouts: slab.GenSlab[VkObjResource]
  pipelines: slab.GenSlab[VkObjResource]
  render_passes: slab.GenSlab[VkObjResource]
  framebuffers: slab.GenSlab[VkObjResource]
  fences: slab.GenSlab[FenceResource]
  semaphores: slab.GenSlab[VkObjResource]
  events: slab.GenSlab[VkObjResource]
  query_pools: slab.GenSlab[VkObjResource]
  swapchains: slab.GenSlab[pipc.HostSwapchainEntry]
  icd_buffers: Array[IcdBufferEntry]
  icd_memories: Array[IcdMemoryEntry]
  icd_fences: Array[IcdFenceEntry]
  dxvk: dxstate.DxvkHandleTables
  replay_table: vk_exec.VkReplayTable
  wsi_vk_image: UInt64
  wsi_export_buf: UInt64
  wsi_export_mem: UInt64
  wsi_export_surface_id: UInt64
  submitted_batches: UInt64
  submitted_records: UInt64
end

impl VmContextEntry
  pub def create(context_id: UInt64, device_slot: UInt8, owner_group_id: UInt64, app_name: StrView, api_version: UInt32) -> VmContextEntry
    VmContextEntry.new(
      alive: true,
      icd_wire_mode: false,
      created_via_ctrl_context: false,
      dxvk_proto_mode: false,
      context_id: context_id,
      device_slot: device_slot,
      owner_group_id: owner_group_id,
      app_name: app_name.to_string,
      api_version: api_version,
      buffers: slab.GenSlab[BufferResource].create_default(handle.HandleType::Buffer, device_slot),
      memories: slab.GenSlab[MemoryResource].create_default(handle.HandleType::DeviceMemory, device_slot),
      images: slab.GenSlab[ImageResource].create_default(handle.HandleType::Image, device_slot),
      image_views: slab.GenSlab[VkObjResource].create_default(handle.HandleType::ImageView, device_slot),
      samplers: slab.GenSlab[VkObjResource].create_default(handle.HandleType::Sampler, device_slot),
      shaders: slab.GenSlab[ShaderResource].create_default(handle.HandleType::ShaderModule, device_slot),
      desc_set_layouts: slab.GenSlab[VkObjResource].create_default(handle.HandleType::DescriptorSetLayout, device_slot),
      desc_pools: slab.GenSlab[VkObjResource].create_default(handle.HandleType::DescriptorPool, device_slot),
      desc_sets: slab.GenSlab[VkObjResource].create_default(handle.HandleType::DescriptorSet, device_slot),
      pipeline_layouts: slab.GenSlab[VkObjResource].create_default(handle.HandleType::PipelineLayout, device_slot),
      pipelines: slab.GenSlab[VkObjResource].create_default(handle.HandleType::Pipeline, device_slot),
      render_passes: slab.GenSlab[VkObjResource].create_default(handle.HandleType::RenderPass, device_slot),
      framebuffers: slab.GenSlab[VkObjResource].create_default(handle.HandleType::Framebuffer, device_slot),
      fences: slab.GenSlab[FenceResource].create_default(handle.HandleType::Fence, device_slot),
      semaphores: slab.GenSlab[VkObjResource].create_default(handle.HandleType::Semaphore, device_slot),
      events: slab.GenSlab[VkObjResource].create_default(handle.HandleType::Event, device_slot),
      query_pools: slab.GenSlab[VkObjResource].create_default(handle.HandleType::QueryPool, device_slot),
      swapchains: slab.GenSlab[pipc.HostSwapchainEntry].create_default(handle.HandleType::Swapchain, device_slot),
      icd_buffers: Array[IcdBufferEntry].new,
      icd_memories: Array[IcdMemoryEntry].new,
      icd_fences: Array[IcdFenceEntry].new,
      dxvk: dxstate.DxvkHandleTables.create,
      replay_table: vk_exec.VkReplayTable.create,
      wsi_vk_image: 0_u64,
      wsi_export_buf: 0_u64,
      wsi_export_mem: 0_u64,
      wsi_export_surface_id: 0_u64,
      submitted_batches: 0_u64,
      submitted_records: 0_u64
    )
  end
end

# Destroys pipeline/descriptor/view/shader/buffer/image/sync objects in strict Vulkan dependency order.
def destroy_context_non_mem_objects!(mut contexts: Array[VmContextEntry], idx: UInt64, mut vk_dev: vk_exec.VkExecDevice)
  fbs = contexts[idx].framebuffers.drain_live!
  for i in 0_u64...fbs.size.to_u64
    if vk_dev.alive? && fbs[i].value.vk_handle != 0_u64 then vk_dev.destroy_framebuffer!(fbs[i].value.vk_handle) end
  end
  pipes = contexts[idx].pipelines.drain_live!
  for i in 0_u64...pipes.size.to_u64
    if vk_dev.alive? && pipes[i].value.vk_handle != 0_u64 then vk_dev.destroy_pipeline!(pipes[i].value.vk_handle) end
  end
  plays = contexts[idx].pipeline_layouts.drain_live!
  for i in 0_u64...plays.size.to_u64
    if vk_dev.alive? && plays[i].value.vk_handle != 0_u64 then vk_dev.destroy_pipeline_layout!(plays[i].value.vk_handle) end
  end
  rps = contexts[idx].render_passes.drain_live!
  for i in 0_u64...rps.size.to_u64
    if vk_dev.alive? && rps[i].value.vk_handle != 0_u64 then vk_dev.destroy_render_pass!(rps[i].value.vk_handle) end
  end
  _ = contexts[idx].desc_sets.drain_live!
  dpools = contexts[idx].desc_pools.drain_live!
  for i in 0_u64...dpools.size.to_u64
    if vk_dev.alive? && dpools[i].value.vk_handle != 0_u64 then vk_dev.destroy_descriptor_pool!(dpools[i].value.vk_handle) end
  end
  dsls = contexts[idx].desc_set_layouts.drain_live!
  for i in 0_u64...dsls.size.to_u64
    if vk_dev.alive? && dsls[i].value.vk_handle != 0_u64 then vk_dev.destroy_descriptor_set_layout!(dsls[i].value.vk_handle) end
  end
  iviews = contexts[idx].image_views.drain_live!
  for i in 0_u64...iviews.size.to_u64
    if vk_dev.alive? && iviews[i].value.vk_handle != 0_u64 then vk_dev.destroy_image_view!(iviews[i].value.vk_handle) end
  end
  samps = contexts[idx].samplers.drain_live!
  for i in 0_u64...samps.size.to_u64
    if vk_dev.alive? && samps[i].value.vk_handle != 0_u64 then vk_dev.destroy_sampler!(samps[i].value.vk_handle) end
  end
  shs = contexts[idx].shaders.drain_live!
  for i in 0_u64...shs.size.to_u64
    if vk_dev.alive? && shs[i].value.vk_handle != 0_u64 then vk_dev.destroy_shader_module!(shs[i].value.vk_handle) end
  end
  bufs = contexts[idx].buffers.drain_live!
  for i in 0_u64...bufs.size.to_u64
    if vk_dev.alive? && bufs[i].value.vk_handle != 0_u64 then vk_dev.destroy_buffer!(bufs[i].value.vk_handle) end
  end
  imgs = contexts[idx].images.drain_live!
  for i in 0_u64...imgs.size.to_u64
    if vk_dev.alive? && imgs[i].value.vk_handle != 0_u64 then vk_dev.destroy_image!(imgs[i].value.vk_handle) end
  end
  qps = contexts[idx].query_pools.drain_live!
  for i in 0_u64...qps.size.to_u64
    if vk_dev.alive? && qps[i].value.vk_handle != 0_u64 then vk_dev.destroy_query_pool!(qps[i].value.vk_handle) end
  end
  fns = contexts[idx].fences.drain_live!
  for i in 0_u64...fns.size.to_u64
    if vk_dev.alive? && fns[i].value.vk_handle != 0_u64 then vk_dev.destroy_fence!(fns[i].value.vk_handle) end
  end
  sems = contexts[idx].semaphores.drain_live!
  for i in 0_u64...sems.size.to_u64
    if vk_dev.alive? && sems[i].value.vk_handle != 0_u64 then vk_dev.destroy_semaphore!(sems[i].value.vk_handle) end
  end
  evs = contexts[idx].events.drain_live!
  for i in 0_u64...evs.size.to_u64
    if vk_dev.alive? && evs[i].value.vk_handle != 0_u64 then vk_dev.destroy_event!(evs[i].value.vk_handle) end
  end
end

def release_context_memories_and_icd!(
  vm_id: StrView,
  mut contexts: Array[VmContextEntry],
  idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  mut vram: ledger.HeliosVramLedger
)
  mems = contexts[idx].memories.drain_live!
  for mi in 0_u64...mems.size.to_u64
    if !mems[mi].value.owned_by_shared
      if vk_dev.alive? && mems[mi].value.vk_handle != 0_u64 then vk_dev.free_memory!(mems[mi].value.vk_handle) end
      if mems[mi].value.is_device_local then _ = vram.release!(vm_id, mems[mi].value.size) end
    end
  end
  for ibi in 0_u64...contexts[idx].icd_buffers.size.to_u64
    if contexts[idx].icd_buffers[ibi].alive
      vh = contexts[idx].icd_buffers[ibi].vk_handle
      contexts[idx].icd_buffers[ibi].alive = false
      if vk_dev.alive? && vh != 0_u64 then vk_dev.destroy_buffer!(vh) end
    end
  end
  for ifi in 0_u64...contexts[idx].icd_fences.size.to_u64
    if contexts[idx].icd_fences[ifi].alive
      vh = contexts[idx].icd_fences[ifi].vk_handle
      contexts[idx].icd_fences[ifi].alive = false
      if vk_dev.alive? && vh != 0_u64 then vk_dev.destroy_fence!(vh) end
    end
  end
  for imi in 0_u64...contexts[idx].icd_memories.size.to_u64
    if contexts[idx].icd_memories[imi].alive
      vh = contexts[idx].icd_memories[imi].vk_handle
      is_dl = contexts[idx].icd_memories[imi].is_device_local
      is_shm = contexts[idx].icd_memories[imi].is_shm_suballoc
      is_sh = contexts[idx].icd_memories[imi].owned_by_shared
      msz = contexts[idx].icd_memories[imi].size
      contexts[idx].icd_memories[imi].alive = false
      if !is_sh
        if !is_shm && vk_dev.alive? && vh != 0_u64 then vk_dev.free_memory!(vh) end
        if is_dl then _ = vram.release!(vm_id, msz) end
      end
    end
  end
end

pub def release_vm_context!(
  vm_id: StrView,
  mut contexts: Array[VmContextEntry],
  idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  mut present_ipc: pipc.PresentIpcClient,
  mut wsi_pool: pipc.WsiSyncSlotPool,
  mut vram: ledger.HeliosVramLedger,
  sb: Option[shm_layout.StatusBlockView]
)
  return if !contexts[idx].alive
  contexts[idx].alive = false
  if vk_dev.alive? then _ = vk_dev.device_wait_idle! end

  dxstate.destroy_all_dxvk_tables!(vm_id, mut contexts[idx].dxvk, mut vk_dev, mut wsi_pool, mut vram, sb)
  destroy_context_non_mem_objects!(mut contexts, idx, mut vk_dev)
  release_context_memories_and_icd!(vm_id, mut contexts, idx, mut vk_dev, mut vram)

  swaps = contexts[idx].swapchains.drain_live!
  for si in 0_u64...swaps.size.to_u64
    e = swaps[si].value
    if present_ipc.connected?
      _ = present_ipc.send_unregister_surface!(present.unregister_surface_new(0_u16, contexts[idx].context_id, e.surface_id))
    end
    _ = wsi_pool.free_pair!(pipc.WsiSyncPair.new(acquire_slot: e.acquire_sync_slot, present_slot: e.present_sync_slot))
  end
  contexts[idx].wsi_vk_image = 0_u64
  if contexts[idx].wsi_export_buf != 0_u64 || contexts[idx].wsi_export_mem != 0_u64
    if vk_dev.alive? then vk_dev.destroy_exported_linear_surface!(contexts[idx].wsi_export_buf, contexts[idx].wsi_export_mem) end
    contexts[idx].wsi_export_buf = 0_u64
    contexts[idx].wsi_export_mem = 0_u64
    contexts[idx].wsi_export_surface_id = 0_u64
  end
  match sb
    when Some(status_view) then _ = vram.mirror_to_status_block(vm_id, status_view)
    when None              then ()
  end
end
